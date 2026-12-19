import pytest
import requests

from aas2rto.query_managers.asassn.asassn_client import AsasSnClient


class MockResponse:

    reason_lookup = {
        200: "OK",
        201: "Created",
        400: "Bad Request",
        403: "Forbidden",
        410: "Gone",
        429: "Too Many Requests",
    }

    def __init__(
        self,
        url: str,
        status_code: int = 200,
        json_data: dict = None,
        headers: dict = None,
    ):
        self.url = url
        self.status_code = status_code
        self.json_data = json_data
        self.headers = headers or {}
        self.reason = self.reason_lookup.get(status_code, "Unknown")

    def json(self) -> dict:
        if self.json_data is None:
            raise ValueError("Response body is not JSON")
        return self.json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} {self.reason}")


@pytest.fixture
def asassn_columns():
    return list(AsasSnClient.lightcurve_columns)


@pytest.fixture
def asassn_rows():
    """From a real 'subtraction' result: one non-detection (mag_err=99.99),
    then two detections."""
    return [
        [2461364.89565, 2461364.89604, "2026-11-20.3956452", "conv_bq879976",
         1.55, -2.26, 16.942, 16.942, 99.99, 174.8, 41.53, 0.511, 0.121,
         0.175, 0.03873, 0, 768.75, 733.8125, 1.3544, 755.375, 717.4375],
        [2461378.06890, 2461378.06930, "2026-12-04.5689", "conv_bA839263",
         1.60, -1.40, 17.209, 15.774, 0.06, 512.1, 18.20, 1.781, 0.095,
         0.150, 0.02100, 0, 700.10, 650.2000, 1.2000, 690.100, 640.2000],
        [2461378.07070, 2461378.07110, "2026-12-04.5707", "conv_bA839265",
         1.62, -1.41, 17.193, 15.753, 0.06, 520.4, 18.30, 1.815, 0.096,
         0.151, 0.02110, 1024, 700.20, 650.3000, 1.2010, 690.200, 640.3000],
    ]


@pytest.fixture
def asassn_api_token():
    return "api_token_1234"


class MockAsasSnServer:
    """Stands in for the /forced/ endpoints. The job id chooses the reply:
    J_running, J_done, J_partial, J_no_data, J_failed, J_cancelled,
    J_expired (410), J_state_expired, J_result_expired, J_throttle, J_all."""

    def __init__(self, api_token: str, columns: list, rows: list):
        self.api_token = api_token
        self.columns = columns
        self.rows = rows
        self.submitted_payloads = []
        self.cancelled_urls = []
        self.job_ids_by_idempotency_key = {}
        self.next_job_id = "J_done00"
        self.submit_status_code = 201
        self.status_code = 200
        self.status_data = {
            "open": True,
            "paused": False,
            "message": "",
            "caller": {"tier": "verified", "images_left_today": 99000},
            "limits": {"fixed_part_charge": 450},
        }

    @staticmethod
    def access_key_for(job_id: str) -> str:
        return f"access_{job_id}"

    def check_token(self, headers: dict):
        if headers is None or headers.get("Authorization") != f"Bearer {self.api_token}":
            raise ValueError(f"bad or missing Authorization header: {headers}")

    def post(self, url: str, headers: dict = None, json: dict = None, timeout=None):
        self.check_token(headers)
        if timeout is None:
            raise ValueError("no timeout")
        self.submitted_payloads.append(json)
        if self.submit_status_code == 429:
            error_data = {
                "error": "too_many_jobs",
                "message": "Too many active jobs.",
                "retry_after": 60,
            }
            return MockResponse(url, 429, error_data)
        if self.submit_status_code == 400:
            error_data = {"error": "invalid_field", "message": "Bad.", "retry_after": None}
            return MockResponse(url, 400, error_data)

        idempotency_key = json["idempotency_key"]
        is_repeat = idempotency_key in self.job_ids_by_idempotency_key
        job_id = self.job_ids_by_idempotency_key.setdefault(
            idempotency_key, self.next_job_id
        )
        reply = {
            "job_id": job_id,
            "access_key": self.access_key_for(job_id),
            "state": "queued",
            "estimate": {"queue_position": 1, "images": None, "fixed_part_charge": 450},
        }
        return MockResponse(url, 200 if is_repeat else 201, reply)

    def get(self, url: str, headers: dict = None, params: dict = None, timeout=None):
        self.check_token(headers)
        if timeout is None:
            raise ValueError("no timeout")
        if url.endswith("/forced/status"):
            return MockResponse(url, self.status_code, self.status_data)

        url_parts = url.rstrip("/").split("/")
        is_result = url_parts[-1] == "result"
        job_id = url_parts[-2] if is_result else url_parts[-1]
        if headers.get("X-Forced-Key") != self.access_key_for(job_id):
            forbidden_data = {"error": "forbidden", "message": "Wrong key."}
            return MockResponse(url, 403, forbidden_data)
        if is_result:
            return self.get_result(url, job_id, params)
        return self.get_job(url, job_id)

    def get_job(self, url: str, job_id: str):
        if job_id.startswith("J_expired"):
            return MockResponse(url, 410, {"error": "expired", "message": "Gone."})
        if job_id.startswith("J_throttle"):
            return MockResponse(url, 429, None, headers={"Retry-After": "30"})

        state_lookup = {
            "J_running": "running",
            "J_partial": "partial",
            "J_failed": "failed",
            "J_cancelled": "cancelled",
            "J_state_expired": "expired",
        }
        state = "done"
        for prefix, prefix_state in state_lookup.items():
            if job_id.startswith(prefix):
                state = prefix_state
        message = {"failed": "Source too bright.", "partial": "Some cameras down."}
        job_data = {
            "job_id": job_id,
            "state": state,
            "images_done": 10 if state == "running" else 69,
            "images_total": 69,
            "images_charged": 519,
            "message": message.get(state, "Finished."),
            "error": None,
        }
        return MockResponse(url, 200, job_data)

    def get_result(self, url: str, job_id: str, params: dict):
        if params != {"format": "json"}:
            raise ValueError(f"expected format=json, got {params}")
        if job_id.startswith("J_result_expired"):
            return MockResponse(url, 410, {"error": "expired", "message": "Gone."})
        rows = [] if job_id.startswith("J_no_data") else self.rows
        table = {"columns": self.columns, "rows": rows, "notes": []}
        if job_id.startswith("J_all"):
            reduced = {"columns": self.columns[:3], "rows": [r[:3] for r in rows]}
            result_data = {
                "job_id": job_id,
                "state": "done",
                "products": {"reduced": reduced, "subtracted": table},
            }
        else:
            result_data = {"job_id": job_id, "state": "done", "products": {}, **table}
        return MockResponse(url, 200, result_data)

    def delete(self, url: str, headers: dict = None, timeout=None):
        self.check_token(headers)
        job_id = url.rstrip("/").split("/")[-1]
        if headers.get("X-Forced-Key") != self.access_key_for(job_id):
            return MockResponse(url, 403, {"error": "forbidden"})
        self.cancelled_urls.append(url)
        return MockResponse(url, 200, {"job_id": job_id, "state": "cancelled"})


@pytest.fixture
def mock_asassn_server(asassn_api_token: str, asassn_columns: list, asassn_rows: list):
    return MockAsasSnServer(asassn_api_token, asassn_columns, asassn_rows)


@pytest.fixture(autouse=True)
def monkeypatch_asassn_requests(
    mock_asassn_server: MockAsasSnServer, monkeypatch: pytest.MonkeyPatch
):
    server = mock_asassn_server
    monkeypatch.setattr("requests.get", server.get)
    monkeypatch.setattr("requests.post", server.post)
    monkeypatch.setattr("requests.delete", server.delete)
    monkeypatch.setattr("requests.Session.get", lambda self, *a, **k: server.get(*a, **k))
    monkeypatch.setattr(
        "requests.Session.post", lambda self, *a, **k: server.post(*a, **k)
    )
    monkeypatch.setattr(
        "requests.Session.delete", lambda self, *a, **k: server.delete(*a, **k)
    )
