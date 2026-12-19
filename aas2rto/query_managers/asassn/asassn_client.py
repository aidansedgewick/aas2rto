from __future__ import annotations  # Must be first import

import enum
import requests
import warnings
from dataclasses import dataclass
from logging import getLogger

import pandas as pd

from astropy.table import Table

logger = getLogger(__name__.split(".")[-1])


class AsasSnClientWarning(UserWarning):
    pass


class AsasSnJobStatus(enum.Enum):
    SUBMITTED_NOT_FINISHED = enum.auto()
    RETURNED_WITH_DATA = enum.auto()
    RETURNED_WITHOUT_DATA = enum.auto()
    RETURNED_WITH_ERROR = enum.auto()
    EXPIRED = enum.auto()  # NO atlas equivalent: result gone after 72h (410).

    @property
    def is_finished(self) -> bool:
        return self is not AsasSnJobStatus.SUBMITTED_NOT_FINISHED

    @property
    def should_resubmit(self) -> bool:
        """EXPIRED is not a failure - the data is still there, we were just too slow."""
        return self is AsasSnJobStatus.EXPIRED


@dataclass(frozen=True)
class AsasSnJobResult:
    job_status: AsasSnJobStatus
    http_code: int
    lightcurve: pd.DataFrame | Table | dict | None = None
    error_message: str | None = None
    images_done: int | None = None
    images_total: int | None = None


class AsasSnClient:
    asassn_base_url = "https://asassn-v3.ifa.hawaii.edu"
    asassn_forced_jobs_url = f"{asassn_base_url}/forced/jobs"
    asassn_forced_status_url = f"{asassn_base_url}/forced/status"
    asassn_default_timeout = 90.0
    known_return_types = ("pandas", "astropy", "records")

    # 'lean' column set returned for star lightcurves.
    lightcurve_columns = (
        "bjd mag mag_err limit flux flux_err quality detected camera image_num curve"
    ).split()

    expected_forced_photom_kwargs = (
        "ra_deg",
        "dec_deg",
        "method",
        "aperture_px",
    )

    JOB_SUBMITTED = 201
    JOB_EXISTS = 200  # Does NOT imply the job is finished!
    JOB_BAD_REQUEST = 400
    JOB_RESULT_EXPIRED = 410  # Result retention is 72h, then it's gone.
    JOB_THROTTLED = 429

    @staticmethod
    def build_asassn_headers(forced_key: str) -> dict:
        """NOTE: the forced service uses its own key header, NOT the bearer token
        used by the main /v3/ API. They are separate credentials with separate
        allowances, so do not pass the v3 token here."""
        return {"X-Forced-Key": forced_key, "Accept": "application/json"}

    @staticmethod
    def check_return_type(return_type: str):
        known_types_str = ", ".join(f"'{x}'" for x in AsasSnClient.known_return_types)
        return_type_err_msg = (
            f"Unknown return_type='\033[33;1m{return_type}\033[0m'. Choose from:\n    "
            f"{known_types_str}"
        )
        if return_type not in AsasSnClient.known_return_types:
            raise ValueError(return_type_err_msg)

    @staticmethod
    def get_empty_lightcurve(return_type: str = "pandas"):
        AsasSnClient.check_return_type(return_type)

        columns = list(AsasSnClient.lightcurve_columns)
        if return_type == "records":
            return []
        elif return_type == "pandas":
            return pd.DataFrame(columns=columns)
        elif return_type == "astropy":
            return Table(names=columns)
        else:
            raise Exception("How did we get here?")

    @staticmethod
    def check_forced_photom_keys(data: dict):
        unexpected_kwargs = set(data.keys()) - set(
            AsasSnClient.expected_forced_photom_kwargs
        )
        if unexpected_kwargs:
            unexp_str = " ".join(f"'\033[31;1m{x}\033[0m'" for x in unexpected_kwargs)
            exp_str = " ".join(
                f"'{x}'" for x in AsasSnClient.expected_forced_photom_kwargs
            )
            msg = (
                f"unexpected keys when submitting forced photom job: \n    {unexp_str}\n"
                f"known kwargs:\n    {exp_str}"
            )
            warnings.warn(AsasSnClientWarning(msg))

    @staticmethod
    def process_job_data(photom_data: list[dict], return_type: str = "pandas"):
        """The forced result endpoint returns format=json|text. We ask for json,
        so this takes already-parsed records rather than atlas' whitespace table."""
        AsasSnClient.check_return_type(return_type)

        if return_type == "records":
            return photom_data
        elif return_type == "pandas":
            return pd.DataFrame.from_records(photom_data)
        elif return_type == "astropy":
            return Table(rows=photom_data) if photom_data else Table()
        else:
            raise Exception("How did we get here?")  # Exc raised in check_return_type()

    def __init__(self, forced_key: str):
        self.forced_key = forced_key
        self.headers = self.build_asassn_headers(self.forced_key)

    def get_forced_photom_status(self, timeout: float = None) -> dict:
        """Is the service open, and how many images do we have left today?
        The forced service has its own daily IMAGE allowance - distinct from
        the v3 API's per-day source request allowance."""
        timeout = timeout or self.asassn_default_timeout
        response = requests.get(
            self.asassn_forced_status_url, headers=self.headers, timeout=timeout
        )
        return response.json()

    def submit_forced_photom_job(
        self, data: dict, timeout: float = None
    ) -> requests.Response:
        self.check_forced_photom_keys(data)
        timeout = timeout or self.asassn_default_timeout
        return requests.post(
            url=self.asassn_forced_jobs_url,
            headers=self.headers,
            json=data,  # NOTE json=, not data=: forced service expects a JSON body.
            timeout=timeout,
        )

    def recover_job_data(
        self,
        job_id: str,
        return_type: str = "pandas",
        timeout: float = None,
        delete_finished: bool = False,
    ) -> AsasSnJobResult:
        """
        Returns
        -------
        job_result : aas2rto.query_managers.asassn.asassn_client.AsasSnJobResult
        """
        self.check_return_type(return_type)
        timeout = timeout or self.asassn_default_timeout

        job_url = f"{self.asassn_forced_jobs_url}/{job_id}"
        with requests.Session() as s:
            job_response = s.get(job_url, headers=self.headers, timeout=timeout)

            if job_response.status_code == self.JOB_RESULT_EXPIRED:
                msg = f"{job_id} result expired (>72h) - resubmit to recover"
                logger.info(msg)
                return AsasSnJobResult(
                    job_status=AsasSnJobStatus.EXPIRED,
                    http_code=job_response.status_code,
                )

            if job_response.status_code >= 400:
                error_message = f"{job_response.status_code}: {job_response.reason}"
                logger.warning(f"For {job_id}:\n    {error_message}")
                return AsasSnJobResult(
                    job_status=AsasSnJobStatus.RETURNED_WITH_ERROR,
                    http_code=job_response.status_code,
                    lightcurve=self.get_empty_lightcurve(return_type=return_type),
                    error_message=error_message,
                )

            job_data: dict = job_response.json()
            images_done = job_data.get("images_done", None)
            images_total = job_data.get("images_total", None)

            # Is the job finished? Poll reports state + image progress.
            job_state = job_data.get("state", None)
            if job_state not in ("done", "error", "failed"):
                return AsasSnJobResult(
                    job_status=AsasSnJobStatus.SUBMITTED_NOT_FINISHED,
                    http_code=job_response.status_code,
                    images_done=images_done,
                    images_total=images_total,
                )

            if job_state in ("error", "failed"):
                error_message = job_data.get("error", None)
                msg = f"For {job_id}:\n    {job_response.status_code}: {error_message}"
                logger.warning(msg)
                return AsasSnJobResult(
                    job_status=AsasSnJobStatus.RETURNED_WITH_ERROR,
                    http_code=job_response.status_code,
                    lightcurve=self.get_empty_lightcurve(return_type=return_type),
                    error_message=error_message,
                    images_done=images_done,
                    images_total=images_total,
                )

            result_response = s.get(
                f"{job_url}/result",
                headers=self.headers,
                params={"format": "json"},
                timeout=timeout,
            )
            if result_response.status_code == self.JOB_RESULT_EXPIRED:
                return AsasSnJobResult(
                    job_status=AsasSnJobStatus.EXPIRED,
                    http_code=result_response.status_code,
                )

            photom_data = result_response.json().get("data", [])
            if len(photom_data) == 0:
                job_status = AsasSnJobStatus.RETURNED_WITHOUT_DATA
                lightcurve = self.get_empty_lightcurve(return_type=return_type)
            else:
                job_status = AsasSnJobStatus.RETURNED_WITH_DATA
                lightcurve = self.process_job_data(photom_data, return_type=return_type)

        job_result = AsasSnJobResult(
            job_status=job_status,
            http_code=result_response.status_code,
            lightcurve=lightcurve,
            images_done=images_done,
            images_total=images_total,
        )
        if delete_finished:
            self.delete_jobs(job_id)
        return job_result

    def delete_jobs(self, job_id_list: str | list[str], timeout: float = None):
        timeout = timeout or self.asassn_default_timeout
        if isinstance(job_id_list, str):
            job_id_list = [job_id_list]  # NOTE: list("abc") == ['a','b','c']!

        logger.info(f"deleting {len(job_id_list)} jobs")
        with requests.Session() as s:
            for job_id in job_id_list:
                s.delete(
                    f"{self.asassn_forced_jobs_url}/{job_id}",
                    headers=self.headers,
                    timeout=timeout,
                )
