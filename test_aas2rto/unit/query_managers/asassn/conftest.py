import pytest

from aas2rto.query_managers.asassn.asassn_client import AsasSnClient


class MockResponse:

    reason_lookup = {
        200: "ok",
        201: "submitted",
        400: "bad request",
        410: "gone",
        429: "server throttled!",
    }

    def __init__(
        self,
        url: str,
        headers: dict[str, str] = None,
        json_data: dict = None,
        status_code: int = 200,
        sent_json: dict = None,
        params: dict = None,
        timeout: float = None,
    ):
        self.url = url
        self.headers = headers
        self.json_data = json_data
        self.status_code = status_code
        self.sent_json = sent_json
        self.params = params
        self.timeout = timeout
        self.reason = self.reason_lookup.get(
            status_code, f"uh-oh, don't know {status_code}"
        )

    def json(self) -> dict:
        if self.json_data is None:
            raise ValueError("Response has no JSON body")
        return self.json_data


@pytest.fixture
def asassn_rows():
    return [
        {"bjd": 2460000.5, "mag": 15.1, "mag_err": 0.05, "limit": 17.0},
        {"bjd": 2460001.5, "mag": 15.2, "mag_err": 0.05, "limit": 17.1},
        {"bjd": 2460002.5, "mag": 99.99, "mag_err": 99.99, "limit": 16.8},
    ]


@pytest.fixture
def asassn_forced_key():
    return "forced_key_1234"


def mock_job_response(job_id: str, url: str, headers: dict, timeout: float):
    """The job id chooses the poll response."""
    if job_id.startswith("J_running"):
        json_data = {"state": "running", "images_done": 10, "images_total": 50}
        status_code = AsasSnClient.JOB_EXISTS
    elif job_id.startswith("J_error"):
        json_data = {"state": "error", "error": "source too bright"}
        status_code = AsasSnClient.JOB_EXISTS
    elif job_id.startswith("J_expired"):
        json_data = None  # 410 body is not JSON
        status_code = AsasSnClient.JOB_RESULT_EXPIRED
    elif job_id.startswith("J_throttle"):
        json_data = None  # Server may send an HTML error page
        status_code = AsasSnClient.JOB_THROTTLED
    else:  # J_done, J_no_data, J_result_expired: all finished.
        json_data = {"state": "done", "images_done": 50, "images_total": 50}
        status_code = AsasSnClient.JOB_EXISTS
    return MockResponse(
        url,
        headers=headers,
        json_data=json_data,
        status_code=status_code,
        timeout=timeout,
    )


def mock_result_response(
    job_id: str, url: str, headers: dict, params: dict, timeout: float, rows: list
):
    if job_id.startswith("J_result_expired"):
        return MockResponse(
            url, headers=headers, status_code=AsasSnClient.JOB_RESULT_EXPIRED
        )
    data = [] if job_id.startswith("J_no_data") else rows
    return MockResponse(
        url, headers=headers, json_data={"data": data}, params=params, timeout=timeout
    )


@pytest.fixture
def deleted_urls():
    return []


@pytest.fixture(autouse=True)
def monkeypatch_asassn_requests(
    asassn_rows: list, deleted_urls: list, monkeypatch: pytest.MonkeyPatch
):

    def mock_get(url: str, headers: dict = None, params=None, timeout=None):
        if headers is None:
            raise ValueError("you didn't provide headers!")

        if url == AsasSnClient.asassn_forced_status_url:
            json_data = {"open": True, "images_remaining": 1000}
            return MockResponse(url, headers=headers, json_data=json_data)

        url_parts = url.rstrip("/").split("/")
        if url_parts[-1] == "result":
            job_id = url_parts[-2]
            return mock_result_response(
                job_id, url, headers, params, timeout, asassn_rows
            )
        return mock_job_response(url_parts[-1], url, headers, timeout)

    def mock_post(url: str, headers: dict = None, json: dict = None, timeout=None):
        if headers is None:
            raise ValueError("you didn't provide headers!")
        status_code = AsasSnClient.JOB_SUBMITTED
        if json.get("method") == "throttle":
            status_code = AsasSnClient.JOB_THROTTLED
        return MockResponse(
            url,
            headers=headers,
            json_data={"job_id": "J_running00"},
            status_code=status_code,
            sent_json=json,
            timeout=timeout,
        )

    def mock_delete(url: str, headers: dict = None, timeout=None):
        deleted_urls.append(url)
        return MockResponse(url, headers=headers, status_code=204)

    monkeypatch.setattr("requests.get", mock_get)
    monkeypatch.setattr("requests.Session.get", lambda self, *a, **k: mock_get(*a, **k))
    monkeypatch.setattr("requests.post", mock_post)
    monkeypatch.setattr(
        "requests.Session.post", lambda self, *a, **k: mock_post(*a, **k)
    )
    monkeypatch.setattr("requests.delete", mock_delete)
    monkeypatch.setattr(
        "requests.Session.delete", lambda self, *a, **k: mock_delete(*a, **k)
    )
