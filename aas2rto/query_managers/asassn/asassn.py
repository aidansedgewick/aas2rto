import json
import warnings
from pathlib import Path

import pandas as pd
import requests

from astropy.time import Time

from aas2rto.exc import UnknownTargetWarning
from aas2rto.query_managers.asassn.asassn_client import (
    AsasSnClient,
    AsasSnJobResult,
    AsasSnJobStatus,
)
from aas2rto.query_managers.base import LightcurveQueryManager
from aas2rto.query_managers.registry import qm_registry
from aas2rto.query_managers.result import QueryManagerResult
from aas2rto.target import Target
from aas2rto.target_lookup import TargetLookup
from aas2rto.utils.files import calc_file_age
from aas2rto.utils.transport import RequestTracker

BJD_TO_MJD_OFFSET = 2400000.5


def process_asassn_lightcurve(lightcurve: pd.DataFrame) -> pd.DataFrame:
    """Add 'mjd' and 'jd' columns from ASAS-SN's 'bjd'.

    BJD differs from JD by at most ~8 minutes (light travel time across
    Earth's orbit): small next to ASAS-SN's ~1 day cadence, so we use it
    directly rather than converting properly."""
    processed_lightcurve = lightcurve.copy()
    if processed_lightcurve.empty:
        bjd_values = []
    else:
        bjd_values = processed_lightcurve["bjd"].to_numpy()
    processed_lightcurve.insert(0, "jd", bjd_values)
    processed_lightcurve.insert(0, "mjd", [x - BJD_TO_MJD_OFFSET for x in bjd_values])
    return processed_lightcurve


class AsasSnCredentialError(Exception):
    pass


@qm_registry.register()
class AsasSnQueryManager(LightcurveQueryManager):
    name = "asassn"

    can_run_concurrently = True
    # Required by LightcurveQueryManager, but unused: files are named by target_id.
    id_resolving_order = ("asassn",)
    submitted_jobs_filename = "submitted_jobs.json"
    default_config = {
        "credentials": None,
        "method": None,
        "aperture_px": None,
        "max_submitted": 10,
        "max_query_time": 180.0,
        "timeout": 90.0,
        "query_faint_limit": 17.0,
        "query_stale_limit": 7.0,
        "query_lightcurve_age": 2.0,
        "query_minimum_score": 0.0,
    }
    required_config_parameters = ("credentials",)
    config_comments = {
        "credentials": "{'forced_key': <>}: the forced-photometry key, NOT the v3 token",
        "method": "Photometry method sent with each job [default: server's]",
        "aperture_px": "Aperture radius [pixels] [default: server's]",
        "max_submitted": "Max jobs waiting at once",
        "max_query_time": "Stop querying after this long in total [s]",
        "timeout": "Timeout for each request [s]",
        "query_faint_limit": "Don't query if last data is fainter than this [mag]",
        "query_stale_limit": "Don't query if last data is older than this [days]",
        "query_lightcurve_age": "Skip re-query if last query is newer than this [days]",
        "query_minimum_score": "Skip targets if last science_score is below this",
    }
    required_directories = ("lightcurves", "jobs")

    def __init__(self, config: dict, target_lookup: TargetLookup, parent_path: Path):
        super().__init__(config, target_lookup, parent_path)

        self.asassn_client = self.build_client_from_credentials()

        # {target_id: job_id}. The server can't list our jobs, so keep them on disk.
        self.submitted_jobs: dict[str, str] = self.read_submitted_jobs()
        self.throttled_target_ids: list[str] = []
        self.server_throttled = False

    def build_client_from_credentials(self) -> AsasSnClient:
        credentials = self.config.get("credentials", None)
        bad_credential_msg = (
            "ASAS-SN config must contain dict 'credentials' with key 'forced_key'. eg.\n"
            "    credentials: {forced_key: abc123}"
        )
        if not isinstance(credentials, dict):
            raise AsasSnCredentialError(bad_credential_msg)
        forced_key = credentials.get("forced_key", None)
        if forced_key is None:
            raise AsasSnCredentialError(bad_credential_msg)
        return AsasSnClient(forced_key)

    def get_lightcurve_filepath(self, target_id: str, fmt: str = "csv") -> Path:
        return self.paths_lookup["lightcurves"] / f"{target_id}.{fmt}"

    def get_submitted_jobs_filepath(self) -> Path:
        return self.paths_lookup["jobs"] / self.submitted_jobs_filename

    def read_submitted_jobs(self) -> dict[str, str]:
        submitted_jobs_filepath = self.get_submitted_jobs_filepath()
        if not submitted_jobs_filepath.exists():
            return {}
        with open(submitted_jobs_filepath) as f:
            return json.load(f)

    def write_submitted_jobs(self):
        submitted_jobs_filepath = self.get_submitted_jobs_filepath()
        temporary_filepath = submitted_jobs_filepath.with_suffix(".tmp")
        with open(temporary_filepath, "w") as f:
            json.dump(self.submitted_jobs, f, indent=2)
        temporary_filepath.replace(submitted_jobs_filepath)  # Atomic: no half-file

    def recover_job_data(
        self, target_id: str, job_id: str, save_lightcurve: bool = True
    ) -> AsasSnJobResult:
        """Does NOT add lightcurves to target."""
        job_result = self.asassn_client.recover_job_data(
            job_id,
            return_type="pandas",
            timeout=self.config["timeout"],
            delete_finished=False,  # Delete them all in one go.
        )

        if not job_result.job_status.is_finished:
            return job_result
        if job_result.job_status is AsasSnJobStatus.EXPIRED:
            return job_result  # No lightcurve: nothing to save.

        lightcurve = process_asassn_lightcurve(job_result.lightcurve)
        if save_lightcurve:
            lightcurve_filepath = self.get_lightcurve_filepath(target_id)
            if len(lightcurve) == 0 and lightcurve_filepath.exists():
                # Keep the old data, but re-write to update the file age.
                lightcurve = pd.read_csv(lightcurve_filepath)
            lightcurve.to_csv(lightcurve_filepath, index=False)
        return job_result

    def recover_submitted_jobs(self, delete_finished_jobs: bool = True):
        finished_target_ids = []
        ongoing_target_ids = []
        error_target_ids = []
        expired_target_ids = []
        finished_job_ids = []

        request_tracker = RequestTracker.start(
            max_query_time=self.config["max_query_time"]
        )
        for target_id, job_id in list(self.submitted_jobs.items()):
            if not request_tracker.safe_to_query():
                break
            try:
                job_result = self.recover_job_data(target_id, job_id)
            except requests.exceptions.ReadTimeout:
                self.logger.error(f"Timeout recovering {target_id}: break")
                break

            job_status = job_result.job_status
            if not job_status.is_finished:
                ongoing_target_ids.append(target_id)
                continue

            self.submitted_jobs.pop(target_id)
            if job_status is AsasSnJobStatus.EXPIRED:
                # Not a failure: forget the job, and it's chosen again next time.
                expired_target_ids.append(target_id)
                continue
            finished_target_ids.append(target_id)
            finished_job_ids.append(job_id)
            if job_status is AsasSnJobStatus.RETURNED_WITH_ERROR:
                error_target_ids.append(target_id)

        self.write_submitted_jobs()
        if delete_finished_jobs and finished_job_ids:
            self.asassn_client.delete_jobs(
                finished_job_ids, timeout=self.config["timeout"]
            )

        self.logger.info(
            f"{len(finished_target_ids)} finished ({len(error_target_ids)} errors), "
            f"{len(ongoing_target_ids)} ongoing, {len(expired_target_ids)} expired"
        )
        return finished_target_ids, ongoing_target_ids, error_target_ids

    def select_lightcurves_to_query(self, t_ref: Time = None) -> list[str]:
        """OVERRIDES superclass's method. Same filters as AtlasQueryManager."""
        t_ref = t_ref or Time.now()

        no_score = 0
        low_score = 0
        recently_updated = 0
        too_faint = 0
        too_stale = 0

        faint_limit = self.config["query_faint_limit"]
        stale_limit = self.config["query_stale_limit"]
        update_interval = self.config["query_lightcurve_age"]
        minimum_score = self.config["query_minimum_score"]

        score_lookup = {}
        for target_id, target in self.target_lookup.items():
            last_score = target.get_latest_science_score()
            if last_score is None:
                no_score = no_score + 1
                continue
            if last_score < minimum_score:
                low_score = low_score + 1
                continue
            lightcurve_filepath = self.get_lightcurve_filepath(target_id)
            if calc_file_age(lightcurve_filepath, t_ref) < update_interval:
                recently_updated = recently_updated + 1
                continue

            compiled_lightcurve = target.compiled_lightcurve
            if compiled_lightcurve is None:
                continue
            valid_lightcurve = compiled_lightcurve[compiled_lightcurve["tag"] == "valid"]
            if len(valid_lightcurve) == 0:
                continue
            if valid_lightcurve["mag"].min() > faint_limit:
                too_faint = too_faint + 1
                continue
            if t_ref.mjd - valid_lightcurve.iloc[-1]["mjd"] > stale_limit:
                too_stale = too_stale + 1
                continue

            score_lookup[target_id] = last_score

        self.logger.info(
            f"Targets not considered:\n"
            f"    {no_score} with no valid score\n"
            f"    {low_score} with low score (<{minimum_score:.1f})\n"
            f"    {recently_updated} updated <{update_interval:.1f}d ago\n"
            f"    {too_faint} with no detections <{faint_limit:.1f}mag\n"
            f"    {too_stale} with no detections <{stale_limit:.1f}d ago"
        )
        score_series = pd.Series(score_lookup, dtype=float)
        score_series.sort_values(inplace=True, ascending=False)
        self.logger.info(f"{len(score_series)} suitable targets")
        return score_series.index.to_list()

    def prepare_job_payload(self, target: Target) -> dict:
        job_payload = {"ra_deg": target.coord.ra.deg, "dec_deg": target.coord.dec.deg}
        for optional_key in ("method", "aperture_px"):
            if self.config[optional_key] is not None:
                job_payload[optional_key] = self.config[optional_key]
        return job_payload

    def submit_job(self, target: Target) -> requests.Response | None:
        if target.coord is None:
            self.logger.warning(f"{target.target_id} has no coordinates: skip submit")
            return None

        job_payload = self.prepare_job_payload(target)
        response = self.asassn_client.submit_forced_photom_job(
            job_payload, timeout=self.config["timeout"]
        )
        if response.status_code in (AsasSnClient.JOB_SUBMITTED, AsasSnClient.JOB_EXISTS):
            self.submitted_jobs[target.target_id] = response.json()["job_id"]
        elif response.status_code == AsasSnClient.JOB_THROTTLED:
            pass  # Caller decides what to do.
        else:
            self.logger.error(
                f"{target.target_id} submit status "
                f"\033[33;1m{response.status_code}\033[0m: {response.reason}"
            )
        return response

    def submit_new_jobs(self, target_id_list: list[str]):
        submitted_target_ids = []
        throttled_target_ids = []
        self.server_throttled = False

        request_tracker = RequestTracker.start(
            max_query_time=self.config["max_query_time"]
        )
        for target_id in target_id_list:
            if not request_tracker.safe_to_query():
                break
            if target_id in self.submitted_jobs:
                continue  # Already waiting on the server
            if self.server_throttled:
                throttled_target_ids.append(target_id)
                continue
            if len(self.submitted_jobs) >= self.config["max_submitted"]:
                throttled_target_ids.append(target_id)
                continue

            target = self.target_lookup.get(target_id, None)
            if target is None:
                msg = f"{target_id} target does not exist!"
                self.logger.warning(msg)
                warnings.warn(UnknownTargetWarning(msg))
                continue

            try:
                response = self.submit_job(target)
            except (requests.exceptions.ReadTimeout, requests.ConnectionError) as e:
                self.logger.error(f"break after {type(e).__name__} for {target_id}")
                break
            if response is None:
                continue
            if target_id in self.submitted_jobs:
                submitted_target_ids.append(target_id)
            elif response.status_code == AsasSnClient.JOB_THROTTLED:
                throttled_target_ids.append(target_id)
                self.server_throttled = True
                self.logger.warning(
                    "\033[33;1mASAS-SN THROTTLED\033[0m: no more jobs for now..."
                )

        self.write_submitted_jobs()
        self.throttled_target_ids = throttled_target_ids
        self.logger.info(
            f"{len(submitted_target_ids)} new submitted, "
            f"{len(throttled_target_ids)} throttled"
        )
        return submitted_target_ids, throttled_target_ids

    def load_single_lightcurve(self, target_id: str, t_ref: Time = None):
        lightcurve_filepath = self.get_lightcurve_filepath(target_id)
        if not lightcurve_filepath.exists():
            return None
        lightcurve = pd.read_csv(lightcurve_filepath)
        if lightcurve.empty:
            return None
        return lightcurve

    def perform_all_tasks(self, iteration: int, t_ref: Time = None):
        t_ref = t_ref or Time.now()

        if iteration == 0:
            self.logger.info("Skip ASAS-SN jobs on iter0: only load existing")
            self.load_target_lightcurves(t_ref=t_ref, only_flag_updated=False)
            return QueryManagerResult(name=self.name, success=True)

        try:
            self.recover_submitted_jobs()
            # Last loop's throttled targets go first: they were chosen earlier.
            query_candidates = self.throttled_target_ids + [
                target_id
                for target_id in self.select_lightcurves_to_query(t_ref=t_ref)
                if target_id not in self.throttled_target_ids
            ]
            self.submit_new_jobs(query_candidates)
        except requests.ConnectionError as e:
            self.logger.error(f"{type(e).__name__}: {e}")
            return QueryManagerResult(name=self.name, success=False, exc=e)

        self.load_target_lightcurves(t_ref=t_ref, only_flag_updated=False)
        self.clear_stale_files()
        return QueryManagerResult(name=self.name, success=True)
