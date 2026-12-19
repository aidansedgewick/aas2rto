from __future__ import annotations  # Must be first import

import enum
import uuid
import warnings
from dataclasses import dataclass
from logging import getLogger

import pandas as pd
import requests

from astropy.table import Table

logger = getLogger(__name__.split(".")[-1])

# API docs: https://asassn-v3.ifa.hawaii.edu/docs/api.html#forced-api


class AsasSnClientWarning(UserWarning):
    pass


class AsasSnJobStatus(enum.Enum):
    SUBMITTED_NOT_FINISHED = enum.auto()
    RETURNED_WITH_DATA = enum.auto()
    RETURNED_WITHOUT_DATA = enum.auto()
    RETURNED_WITH_ERROR = enum.auto()
    EXPIRED = enum.auto()  # Result kept for 72h, then gone (HTTP 410).

    @property
    def is_finished(self) -> bool:
        return self is not AsasSnJobStatus.SUBMITTED_NOT_FINISHED

    @property
    def should_resubmit(self) -> bool:
        """EXPIRED is not a failure: the images are still there, we were too slow."""
        return self is AsasSnJobStatus.EXPIRED


@dataclass(frozen=True)
class AsasSnSubmission:
    http_code: int
    idempotency_key: str
    job_id: str | None = None
    access_key: str | None = None  # Needed to read or cancel the job.
    error: str | None = None  # Server's error code, eg. 'allowance_exhausted'
    message: str | None = None
    retry_after: float | None = None  # Seconds, from the body or Retry-After header

    @property
    def is_submitted(self) -> bool:
        return self.job_id is not None and self.access_key is not None

    @property
    def is_throttled(self) -> bool:
        return self.http_code == AsasSnClient.HTTP_THROTTLED


@dataclass(frozen=True)
class AsasSnJobResult:
    job_status: AsasSnJobStatus
    http_code: int
    job_state: str | None = None  # Server's own state, eg. 'partial'
    lightcurve: pd.DataFrame | Table | list | None = None
    error: str | None = None
    message: str | None = None
    images_done: int | None = None
    images_total: int | None = None
    images_charged: int | None = None


def read_json_body(response: requests.Response) -> dict:
    """Error pages may not be JSON: return {} rather than raise."""
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def read_retry_after(response: requests.Response, body: dict) -> float | None:
    retry_after = body.get("retry_after", None)
    if retry_after is None:
        retry_after = response.headers.get("Retry-After", None)
    try:
        return float(retry_after) if retry_after is not None else None
    except (TypeError, ValueError):
        return None  # Retry-After may be an HTTP date: not handled.


class AsasSnClient:
    default_base_url = "https://asassn-v3.ifa.hawaii.edu"
    default_timeout = 90.0
    known_return_types = ("pandas", "astropy", "records")

    known_methods = ("all", "aperture", "subtraction_ref", "subtraction")
    known_job_parameters = (
        "ra_deg",
        "dec_deg",
        "method",
        "aperture_px",
        "last_days",
        "jd_min",
        "jd_max",
        "existing_ok",
        "tolerance_arcsec",
        "pm_ra_masyr",
        "pm_dec_masyr",
        "pm_epoch_jyear",
        "source",
    )

    running_states = ("queued", "planning", "running", "finalising")
    data_states = ("done", "partial")
    failed_states = ("failed", "cancelled")
    expired_state = "expired"

    # Columns of a 'subtraction' result: for empty lightcurves.
    lightcurve_columns = (
        "JD BJD UT_date IMAGE FWHM Diff Limit mag mag_err counts counts_err "
        "flux(mJy) flux_err WCS_med ZP_fit_std qual x y flat ref_x ref_y"
    ).split()

    HTTP_JOB_EXISTS = 200  # Same idempotency key: same job. NOT 'finished'.
    HTTP_JOB_SUBMITTED = 201
    HTTP_EXPIRED = 410
    HTTP_THROTTLED = 429

    def __init__(
        self, api_token: str, base_url: str = None, timeout: float = None
    ):
        self.api_token = api_token
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.timeout = timeout or self.default_timeout
        self.status_url = f"{self.base_url}/forced/status"
        self.jobs_url = f"{self.base_url}/forced/jobs"

    def build_token_headers(self) -> dict:
        """Submitting and status use the Sky Patrol API token."""
        return {"Authorization": f"Bearer {self.api_token}", "Accept": "application/json"}

    def build_job_headers(self, access_key: str) -> dict:
        """Reading or cancelling a job uses that job's access key. The token is
        sent as well: the docs say a job made by an account belongs to it."""
        return {**self.build_token_headers(), "X-Forced-Key": access_key}

    def get_job_url(self, job_id: str) -> str:
        return f"{self.jobs_url}/{job_id}"

    @staticmethod
    def new_idempotency_key() -> str:
        """36 characters of hex digits and hyphens: within the 16-64 allowed."""
        return str(uuid.uuid4())

    @classmethod
    def check_return_type(cls, return_type: str):
        if return_type not in cls.known_return_types:
            known_types_str = ", ".join(f"'{x}'" for x in cls.known_return_types)
            msg = (
                f"Unknown return_type='\033[33;1m{return_type}\033[0m'. "
                f"Choose from:\n    {known_types_str}"
            )
            raise ValueError(msg)

    @classmethod
    def check_job_parameters(cls, job_parameters: dict):
        """Raise for what the server would always reject; warn for unknown keys."""
        for required_key in ("ra_deg", "dec_deg", "method"):
            if job_parameters.get(required_key, None) is None:
                raise ValueError(f"job parameters must include '{required_key}'")
        method = job_parameters["method"]
        if method not in cls.known_methods:
            raise ValueError(f"method='{method}' not in {cls.known_methods}")
        has_last_days = job_parameters.get("last_days", None) is not None
        has_jd_min = job_parameters.get("jd_min", None) is not None
        if has_last_days and has_jd_min:
            raise ValueError("give 'last_days' or 'jd_min' (+ 'jd_max'), not both")

        unknown_keys = set(job_parameters) - set(cls.known_job_parameters)
        if unknown_keys:
            unknown_str = " ".join(f"'\033[31;1m{x}\033[0m'" for x in sorted(unknown_keys))
            known_str = " ".join(f"'{x}'" for x in cls.known_job_parameters)
            msg = f"unknown job parameters:\n    {unknown_str}\nknown:\n    {known_str}"
            warnings.warn(AsasSnClientWarning(msg))

    @classmethod
    def get_empty_lightcurve(cls, return_type: str = "pandas"):
        cls.check_return_type(return_type)
        if return_type == "records":
            return []
        if return_type == "pandas":
            return pd.DataFrame(columns=cls.lightcurve_columns)
        return Table(names=cls.lightcurve_columns)

    @classmethod
    def process_job_data(
        cls, columns: list[str], rows: list[list], return_type: str = "pandas"
    ):
        """The result gives 'columns' once, and each row as a list of values."""
        cls.check_return_type(return_type)
        if len(rows) == 0:
            if return_type == "records":
                return []
            if return_type == "pandas":
                return pd.DataFrame(columns=columns)
            return Table(names=columns)
        if return_type == "records":
            return [dict(zip(columns, row)) for row in rows]
        if return_type == "pandas":
            return pd.DataFrame(rows, columns=columns)
        return Table(rows=rows, names=columns)

    def get_forced_photom_status(self) -> dict:
        """Service state, and 'caller' (tier, images_left_today, active_jobs_allowed)
        and 'limits' (methods, apertures, fixed_part_charge, ...)."""
        response = requests.get(
            self.status_url, headers=self.build_token_headers(), timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()

    def submit_forced_photom_job(
        self, job_parameters: dict, idempotency_key: str = None
    ) -> AsasSnSubmission:
        """Pass the same idempotency_key to retry a submit that timed out:
        the server returns the same job instead of charging for a new one."""
        self.check_job_parameters(job_parameters)
        idempotency_key = idempotency_key or self.new_idempotency_key()
        payload = {**job_parameters, "idempotency_key": idempotency_key}

        response = requests.post(
            self.jobs_url,
            headers=self.build_token_headers(),
            json=payload,  # Server requires application/json
            timeout=self.timeout,
        )
        body = read_json_body(response)
        return AsasSnSubmission(
            http_code=response.status_code,
            idempotency_key=idempotency_key,
            job_id=body.get("job_id", None) if response.status_code < 400 else None,
            access_key=body.get("access_key", None) if response.status_code < 400 else None,
            error=body.get("error", None),
            message=body.get("message", None),
            retry_after=read_retry_after(response, body),
        )

    def recover_job_data(
        self,
        job_id: str,
        access_key: str,
        return_type: str = "pandas",
        product: str = "subtracted",
    ) -> AsasSnJobResult:
        """
        product : only used for method='all', whose result has one table per
            product ('reduced' and 'subtracted').
        """
        self.check_return_type(return_type)
        job_url = self.get_job_url(job_id)
        job_headers = self.build_job_headers(access_key)

        with requests.Session() as session:
            job_response = session.get(job_url, headers=job_headers, timeout=self.timeout)
            if job_response.status_code == self.HTTP_EXPIRED:
                logger.info(f"{job_id} expired (>72h): resubmit to recover")
                return AsasSnJobResult(
                    job_status=AsasSnJobStatus.EXPIRED,
                    http_code=job_response.status_code,
                    job_state=self.expired_state,
                )
            job_data = read_json_body(job_response)
            if job_response.status_code >= 400:
                return self._build_error_result(job_id, job_response, job_data, return_type)

            job_state = job_data.get("state", None)
            progress = dict(
                images_done=job_data.get("images_done", None),
                images_total=job_data.get("images_total", None),
                images_charged=job_data.get("images_charged", None),
            )
            if job_state in self.running_states:
                return AsasSnJobResult(
                    job_status=AsasSnJobStatus.SUBMITTED_NOT_FINISHED,
                    http_code=job_response.status_code,
                    job_state=job_state,
                    **progress,
                )
            if job_state == self.expired_state:
                return AsasSnJobResult(
                    job_status=AsasSnJobStatus.EXPIRED,
                    http_code=job_response.status_code,
                    job_state=job_state,
                    **progress,
                )
            if job_state not in self.data_states:  # failed, cancelled, or unknown
                if job_state not in self.failed_states:
                    logger.warning(f"{job_id}: unknown state '{job_state}', treat as failed")
                return self._build_error_result(
                    job_id, job_response, job_data, return_type, **progress
                )

            if job_state == "partial":
                message = job_data.get("message", None)
                logger.warning(f"{job_id} partial: {message}")

            result_response = session.get(
                f"{job_url}/result",
                headers=job_headers,
                params={"format": "json"},
                timeout=self.timeout,
            )
            if result_response.status_code == self.HTTP_EXPIRED:
                return AsasSnJobResult(
                    job_status=AsasSnJobStatus.EXPIRED,
                    http_code=result_response.status_code,
                    job_state=self.expired_state,
                    **progress,
                )
            result_data = read_json_body(result_response)
            if result_response.status_code >= 400:
                return self._build_error_result(
                    job_id, result_response, result_data, return_type, **progress
                )

        table_data = result_data
        if "columns" not in result_data:  # method='all': one table per product
            table_data = result_data.get("products", {}).get(product, {})
        columns = table_data.get("columns", None) or self.lightcurve_columns
        rows = table_data.get("rows", None) or []
        lightcurve = self.process_job_data(columns, rows, return_type=return_type)
        if len(rows) > 0:
            job_status = AsasSnJobStatus.RETURNED_WITH_DATA
        else:
            job_status = AsasSnJobStatus.RETURNED_WITHOUT_DATA
        return AsasSnJobResult(
            job_status=job_status,
            http_code=result_response.status_code,
            job_state=job_state,
            lightcurve=lightcurve,
            message=job_data.get("message", None),
            **progress,
        )

    def _build_error_result(
        self,
        job_id: str,
        response: requests.Response,
        body: dict,
        return_type: str,
        **progress,
    ) -> AsasSnJobResult:
        error = body.get("error", None)
        message = body.get("message", None) or response.reason
        logger.warning(f"For {job_id}:\n    {response.status_code} {error}: {message}")
        return AsasSnJobResult(
            job_status=AsasSnJobStatus.RETURNED_WITH_ERROR,
            http_code=response.status_code,
            job_state=body.get("state", None),
            lightcurve=self.get_empty_lightcurve(return_type=return_type),
            error=error,
            message=message,
            **progress,
        )

    def cancel_job(self, job_id: str, access_key: str) -> requests.Response:
        """DELETE cancels a job. Images already measured stay charged.
        There is no call to delete a finished result: it expires after 72h."""
        return requests.delete(
            self.get_job_url(job_id),
            headers=self.build_job_headers(access_key),
            timeout=self.timeout,
        )
