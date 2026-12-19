from __future__ import annotations  # Must be first import

import json
import os
import re
import time
import warnings
from pathlib import Path

import pandas as pd
import requests

from astropy.time import Time

from aas2rto.exc import ConfigError, ConfigWarning, UnknownTargetWarning
from aas2rto.query_managers.asassn.asassn_client import (
    AsasSnClient,
    AsasSnJobResult,
    AsasSnJobStatus,
    AsasSnSubmission,
)
from aas2rto.query_managers.base import LightcurveQueryManager
from aas2rto.query_managers.registry import qm_registry
from aas2rto.query_managers.result import QueryManagerResult
from aas2rto.target import Target
from aas2rto.target_lookup import TargetLookup
from aas2rto.utils.files import calc_file_age
from aas2rto.utils.transport import RequestTracker

JD_TO_MJD_OFFSET = 2400000.5
OWNER_READ = 0o400
GROUP_OR_OTHER_WRITE = 0o022


def parse_file_permissions(permissions: str) -> int:
    """'600', '0600' or '0o640' -> int, as for chmod.

    Must be a quoted string: in YAML an unquoted 600 is the decimal number 600,
    and 0600 is read as octal by PyYAML but not by YAML 1.2 parsers."""
    if not isinstance(permissions, str):
        raise ConfigError(
            f"submitted_jobs_file_permissions={permissions!r}: write it as a quoted "
            "octal string, eg. '600' (owner only) or '640' (group can read)"
        )
    octal_digits = permissions.lower()
    if octal_digits.startswith("0o"):
        octal_digits = octal_digits[2:]
    if not re.fullmatch(r"0?[0-7]{3}", octal_digits):
        raise ConfigError(
            f"submitted_jobs_file_permissions='{permissions}' is not three octal "
            "digits (0-7), eg. '600'. Setuid, setgid and sticky bits aren't allowed."
        )
    file_permissions = int(octal_digits, 8)
    if not file_permissions & OWNER_READ:
        raise ConfigError(
            f"submitted_jobs_file_permissions='{permissions}': the owner must be "
            "able to read the file, which is read back on startup"
        )
    if file_permissions & GROUP_OR_OTHER_WRITE:
        msg = (
            f"submitted_jobs_file_permissions='{permissions}' lets others write "
            "the file, and so change which jobs are read"
        )
        warnings.warn(ConfigWarning(msg))
    return file_permissions


def process_asassn_lightcurve(lightcurve: pd.DataFrame) -> pd.DataFrame:
    """Add 'mjd' from ASAS-SN's 'JD' column."""
    processed_lightcurve = lightcurve.copy()
    if processed_lightcurve.empty:
        mjd_values = []
    else:
        mjd_values = processed_lightcurve["JD"].to_numpy() - JD_TO_MJD_OFFSET
    processed_lightcurve.insert(0, "mjd", mjd_values)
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
    # Images charged per job on top of those measured; the status reply has
    # the current value under limits.fixed_part_charge.
    default_fixed_part_charge = 450
    default_config = {
        "credentials": None,
        "method": "subtraction",
        "aperture_px": None,
        "lightcurve_query_lookback": 30.0,
        "max_submitted": 4,
        "max_query_time": 180.0,
        "timeout": 90.0,
        "query_faint_limit": 17.0,
        "query_stale_limit": 7.0,
        "query_lightcurve_age": 2.0,
        "query_minimum_score": 0.0,
        "submitted_jobs_file_permissions": "600",
    }
    required_config_parameters = ("credentials",)
    config_comments = {
        "credentials": "{'api_token': <>}: Sky Patrol API token, from your account page",
        "method": "'subtraction' (difference flux), 'subtraction_ref', 'aperture'",
        "aperture_px": "Aperture: 0.75, 1, 1.25, 1.5, 2 or 3 [default: server's]",
        "lightcurve_query_lookback": "First query for a target covers this long [days]",
        "max_submitted": "Max jobs waiting at once (server: 4 for verified accounts)",
        "max_query_time": "Stop querying after this long in total [s]",
        "timeout": "Timeout for each request [s]",
        "query_faint_limit": "Don't query if last data is fainter than this [mag]",
        "query_stale_limit": "Don't query if last data is older than this [days]",
        "query_lightcurve_age": "Skip re-query if last query is newer than this [days]",
        "query_minimum_score": "Skip targets if last science_score is below this",
        "submitted_jobs_file_permissions": (
            "Quoted octal, as for chmod: '600' (owner only) or '640' (group can "
            "read). The file holds each job's access key"
        ),
    }
    required_directories = ("lightcurves", "jobs")

    def __init__(self, config: dict, target_lookup: TargetLookup, parent_path: Path):
        super().__init__(config, target_lookup, parent_path)

        self.submitted_jobs_file_permissions = parse_file_permissions(
            self.config["submitted_jobs_file_permissions"]
        )
        self.asassn_client = self.build_client_from_credentials()

        # {target_id: {"job_id": ..., "access_key": ...}}. The server can't list
        # our jobs, and each job needs its own key to read: keep them on disk.
        self.submitted_jobs: dict[str, dict] = self.read_submitted_jobs()
        # {target_id: idempotency_key} for submits that timed out: retrying with
        # the same key gets the same job, instead of paying for a second one.
        self.pending_idempotency_keys: dict[str, str] = {}
        self.throttled_target_ids: list[str] = []
        self.server_throttled = False
        self.submit_not_before = 0.0  # time.time() from server's retry_after
        self.fixed_part_charge = self.default_fixed_part_charge

    def build_client_from_credentials(self) -> AsasSnClient:
        credentials = self.config.get("credentials", None)
        bad_credential_msg = (
            "ASAS-SN config must contain dict 'credentials' with key 'api_token' "
            "(your Sky Patrol API token). eg.\n    credentials: {api_token: abc123}"
        )
        if not isinstance(credentials, dict):
            raise AsasSnCredentialError(bad_credential_msg)
        api_token = credentials.get("api_token", None)
        if api_token is None:
            raise AsasSnCredentialError(bad_credential_msg)
        return AsasSnClient(api_token, timeout=self.config["timeout"])

    def get_lightcurve_filepath(self, target_id: str, fmt: str = "csv") -> Path:
        return self.paths_lookup["lightcurves"] / f"{target_id}.{fmt}"

    def move_lightcurve_to_current_id(self, target: Target) -> Path:
        """Lightcurve files are named by target_id, which changes when a target
        is renamed (eg. to its TNS name). If this target's file is under an
        older id (kept in alt_ids), rename it. Returns the current path.
        Until targets have a stable uid: see claude/issues.md."""
        current_filepath = self.get_lightcurve_filepath(target.target_id)
        if current_filepath.exists():
            return current_filepath
        for alt_id in target.alt_ids.values():
            old_filepath = self.get_lightcurve_filepath(alt_id)
            if old_filepath.exists():
                old_filepath.replace(current_filepath)
                self.logger.info(f"renamed LC {alt_id} -> {target.target_id}")
                break
        return current_filepath

    def update_submitted_job_ids(self):
        """Re-key jobs (and pending idempotency keys) whose target was renamed
        after submission: TargetLookup.get() resolves the old id."""
        for job_lookup in (self.submitted_jobs, self.pending_idempotency_keys):
            for submitted_id in list(job_lookup.keys()):
                target = self.target_lookup.get(submitted_id, None)
                if target is None or target.target_id == submitted_id:
                    continue
                job_value = job_lookup.pop(submitted_id)
                if target.target_id in job_lookup:
                    # Two merged targets both had jobs: keep the current one's.
                    msg = f"drop {submitted_id} job: {target.target_id} has one"
                    self.logger.warning(msg)
                    continue
                job_lookup[target.target_id] = job_value

    def read_images_left_today(self) -> int:
        """How many images we may still spend today. 0 if the service is closed
        or paused, or the status can't be read: submitting would fail anyway."""
        try:
            status = self.asassn_client.get_forced_photom_status()
        except requests.HTTPError as e:
            self.logger.warning(f"can't read ASAS-SN status ({e}): no new jobs")
            return 0
        if not status.get("open", False) or status.get("paused", False):
            message = status.get("message", "")
            self.logger.warning(f"ASAS-SN forced photometry closed: {message}")
            return 0
        limits = status.get("limits", {})
        self.fixed_part_charge = limits.get(
            "fixed_part_charge", self.default_fixed_part_charge
        )
        images_left_today = status.get("caller", {}).get("images_left_today", None)
        if images_left_today is None:
            self.logger.warning("status has no caller.images_left_today: no new jobs")
            return 0
        return images_left_today

    def get_submitted_jobs_filepath(self) -> Path:
        return self.paths_lookup["jobs"] / self.submitted_jobs_filename

    def read_submitted_jobs(self) -> dict[str, dict]:
        submitted_jobs_filepath = self.get_submitted_jobs_filepath()
        if not submitted_jobs_filepath.exists():
            return {}
        with open(submitted_jobs_filepath) as f:
            return json.load(f)

    def write_submitted_jobs(self):
        """Holds job access keys, so it's written with
        submitted_jobs_file_permissions (default '600', owner only), not
        open()'s default (usually 644, readable by all)."""
        submitted_jobs_filepath = self.get_submitted_jobs_filepath()
        temporary_filepath = submitted_jobs_filepath.with_suffix(".tmp")
        # A mode is only applied when a file is created: remove any leftover.
        temporary_filepath.unlink(missing_ok=True)
        with open(temporary_filepath, "w", opener=self.open_with_permissions) as f:
            json.dump(self.submitted_jobs, f, indent=2)
        temporary_filepath.replace(submitted_jobs_filepath)  # Atomic: no half-file

    def open_with_permissions(self, path: str, flags: int) -> int:
        """Create owner-only, then set the configured mode exactly: fchmod
        isn't reduced by the umask, as the mode given to os.open is."""
        file_descriptor = os.open(path, flags, 0o600)
        os.fchmod(file_descriptor, self.submitted_jobs_file_permissions)
        return file_descriptor

    def recover_job_data(
        self, target_id: str, job_id: str, access_key: str, save_lightcurve: bool = True
    ) -> AsasSnJobResult:
        """Does NOT add lightcurves to target."""
        job_result = self.asassn_client.recover_job_data(
            job_id, access_key, return_type="pandas"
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

    def recover_submitted_jobs(self):
        self.update_submitted_job_ids()

        finished_target_ids = []
        ongoing_target_ids = []
        error_target_ids = []
        expired_target_ids = []

        request_tracker = RequestTracker.start(
            max_query_time=self.config["max_query_time"]
        )
        for target_id, job_info in list(self.submitted_jobs.items()):
            if not request_tracker.safe_to_query():
                break
            try:
                job_result = self.recover_job_data(
                    target_id, job_info["job_id"], job_info["access_key"]
                )
            except requests.exceptions.ReadTimeout:
                self.logger.error(f"Timeout recovering {target_id}: break")
                break

            job_status = job_result.job_status
            if not job_status.is_finished:
                ongoing_target_ids.append(target_id)
                continue

            # Finished jobs aren't cancelled: the server drops results after 72h.
            self.submitted_jobs.pop(target_id)
            if job_status is AsasSnJobStatus.EXPIRED:
                # Not a failure: forget the job, and it's chosen again next time.
                expired_target_ids.append(target_id)
                continue
            finished_target_ids.append(target_id)
            if job_status is AsasSnJobStatus.RETURNED_WITH_ERROR:
                error_target_ids.append(target_id)

        self.write_submitted_jobs()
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
            lightcurve_filepath = self.move_lightcurve_to_current_id(target)
            if calc_file_age(lightcurve_filepath, t_ref) < update_interval:
                recently_updated = recently_updated + 1
                continue

            compiled_lightcurve = target.compiled_lightcurve
            if compiled_lightcurve is None:
                continue
            valid_lightcurve = compiled_lightcurve[
                compiled_lightcurve["tag"] == "valid"
            ]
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

    def prepare_job_parameters(self, target: Target) -> dict:
        """The result replaces the saved file, so a re-query starts where the
        saved lightcurve starts (as ATLAS does). Measurements the server already
        has are reused ('existing_ok', default true)."""
        job_parameters = {
            "ra_deg": target.coord.ra.deg,
            "dec_deg": target.coord.dec.deg,
            "method": self.config["method"],
        }
        if self.config["aperture_px"] is not None:
            job_parameters["aperture_px"] = self.config["aperture_px"]

        existing_lightcurve = target.get_target_data(self.name).lightcurve
        if existing_lightcurve is not None and len(existing_lightcurve) > 0:
            job_parameters["jd_min"] = existing_lightcurve["JD"].min() - 1e-3
        else:
            job_parameters["last_days"] = self.config["lightcurve_query_lookback"]
        return job_parameters

    def submit_job(self, target: Target) -> AsasSnSubmission | None:
        target_id = target.target_id
        if target.coord is None:
            self.logger.warning(f"{target_id} has no coordinates: skip submit")
            return None

        job_parameters = self.prepare_job_parameters(target)
        idempotency_key = self.pending_idempotency_keys.setdefault(
            target_id, AsasSnClient.new_idempotency_key()
        )
        submission = self.asassn_client.submit_forced_photom_job(
            job_parameters, idempotency_key=idempotency_key
        )
        # Got an answer: a later submit for this target is a new request.
        self.pending_idempotency_keys.pop(target_id)

        if submission.is_submitted:
            self.submitted_jobs[target_id] = {
                "job_id": submission.job_id,
                "access_key": submission.access_key,
            }
        elif not submission.is_throttled:
            self.logger.error(
                f"{target_id} submit status \033[33;1m{submission.http_code}\033[0m: "
                f"{submission.error}: {submission.message}"
            )
        return submission

    def submit_new_jobs(self, target_id_list: list[str]):
        submitted_target_ids = []
        throttled_target_ids = []
        self.server_throttled = time.time() < self.submit_not_before
        self.update_submitted_job_ids()

        images_left_today = 0
        if not self.server_throttled and target_id_list:
            images_left_today = self.read_images_left_today()

        request_tracker = RequestTracker.start(
            max_query_time=self.config["max_query_time"]
        )
        for candidate_id in target_id_list:
            if not request_tracker.safe_to_query():
                break
            target = self.target_lookup.get(candidate_id, None)
            if target is None:
                msg = f"{candidate_id} target does not exist!"
                self.logger.warning(msg)
                warnings.warn(UnknownTargetWarning(msg))
                continue
            target_id = target.target_id  # candidate_id may be an older name

            if target_id in self.submitted_jobs:
                continue  # Already waiting on the server
            if target_id in throttled_target_ids:
                continue  # Listed twice, under an old and a new name
            if self.server_throttled:
                throttled_target_ids.append(target_id)
                continue
            if len(self.submitted_jobs) >= self.config["max_submitted"]:
                throttled_target_ids.append(target_id)
                continue
            if images_left_today < self.fixed_part_charge:
                # Each job costs at least the fixed charge: wait for tomorrow.
                throttled_target_ids.append(target_id)
                continue

            try:
                submission = self.submit_job(target)
            except (requests.exceptions.ReadTimeout, requests.ConnectionError) as e:
                # Idempotency key kept: the next try won't make a second job.
                self.logger.error(f"break after {type(e).__name__} for {target_id}")
                break
            if submission is None:
                continue
            if submission.is_submitted:
                submitted_target_ids.append(target_id)
                # Lower bound: the images measured are charged on top.
                images_left_today = images_left_today - self.fixed_part_charge
            elif submission.is_throttled:
                throttled_target_ids.append(target_id)
                self.server_throttled = True
                retry_after = submission.retry_after or 0.0
                self.submit_not_before = time.time() + retry_after
                self.logger.warning(
                    f"\033[33;1mASAS-SN THROTTLED\033[0m ({submission.error}): "
                    f"no more jobs for {retry_after:.0f}s"
                )

        self.write_submitted_jobs()
        self.throttled_target_ids = throttled_target_ids
        self.logger.info(
            f"{len(submitted_target_ids)} new submitted, "
            f"{len(throttled_target_ids)} throttled"
        )
        return submitted_target_ids, throttled_target_ids

    def load_single_lightcurve(self, target_id: str, t_ref: Time = None):
        target = self.target_lookup[target_id]
        lightcurve_filepath = self.move_lightcurve_to_current_id(target)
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
