import hashlib
import json
import pytest
import requests
from pathlib import Path

from astropy.time import Time

from aas2rto.exc import MissingKeysError, UnexpectedKeysError
from aas2rto.utils.transport import RequestTracker
from aas2rto.web.publishers.registry import publisher_registry
from aas2rto.web.publishers.result import PublisherResult
from aas2rto.web.publishers.vercel_publisher import (
    VercelPublisher,
    VercelProjectVerificationError,
)


@pytest.fixture
def web_base_path(tmp_path: Path):
    web_base_path = tmp_path / "static"
    web_base_path.mkdir(exist_ok=True, parents=True)
    return web_base_path


@pytest.fixture
def vercel_config():
    return {
        "project_token": "test_token",
        "project_name": "test_project",
    }


class MockResponse(requests.Response):
    pass # To test that MockResponse is returned instead of 'real' req.Response...


@pytest.fixture(autouse=True)
def patch_requests_post(monkeypatch: pytest.MonkeyPatch):
    def mock_post(*args, data: bytes = None, **kwargs):
        resp = MockResponse()
        resp.status_code = 200
        resp.reason = "ok"
        if data is not None:
            data_str = data.decode() if isinstance(data, bytes) else str(data)
            if "fail" in data_str:
                resp.status_code = 400
                resp.reason = "Failure requested"
            resp._content = data

        return resp

    monkeypatch.setattr(requests.Session, "post", mock_post)


@pytest.fixture(autouse=True)
def patch_requests_get(monkeypatch: pytest.MonkeyPatch):
    def mock_get(self, url: str, **kwargs):
        resp = MockResponse()
        resp.status_code = 200
        resp.reason = "ok"
        if "fail" in url:
            resp.status_code = 404
            resp.reason = "Failure requested"

        return resp

    monkeypatch.setattr(requests.Session, "get", mock_get)

@pytest.fixture(autouse=True)
def patch_requests_delete(monkeypatch: pytest.MonkeyPatch):
    def mock_delete(self, url: str, **kwargs):
        resp = MockResponse()
        resp.status_code = 200
        resp.reason = "ok"
        if "fail" in url:
            resp.status_code = 404
            resp.reason = "Failure requested"
        
        return resp
    
    monkeypatch.setattr(requests.Session, "delete", mock_delete)

@pytest.fixture
def patched_publisher(
    vercel_config: dict,
    web_base_path: Path,
):
    publisher = VercelPublisher(vercel_config, web_base_path)
    publisher.vercel_client.vercel_api = "https://example.com"  # NEVER contact real api
    return publisher


##== Test fixtures work


class Test__PatchedRequests:
    def test__session(self, patch_requests_post: None):
        # Arrange
        session = requests.Session()

        # Act
        resp = session.post("blah", data="test_data".encode())

        # Assert
        assert isinstance(resp, MockResponse)

    def test__request_failure(self, patch_requests_post):
        # Act
        with requests.Session() as session:
            resp = session.post("blah", data="please fail".encode())

        # Assert
        assert resp.status_code == 400

    def test__mock_resp_raise_for_status(self, patch_requests_post):
        # Arrange
        with requests.Session() as session:
            resp = session.post("blah", data="please fail".encode())

        # Act
        with pytest.raises(requests.HTTPError):
            resp.raise_for_status()


##===== Real tests start here!


class Test__VercelInit:
    def test__init_normal(
        self, vercel_config: dict, web_base_path: Path, tmp_path: Path
    ):
        # Act
        vp = VercelPublisher(vercel_config, web_base_path)

        # Assert
        assert isinstance(vp.config, dict)
        assert vp.manifest_filepath == tmp_path / "vercel_manifest.json"

    def test__no_token_raises(self, vercel_config: dict, web_base_path: Path):
        # Arrange
        vercel_config.pop("project_token")

        # Act
        with pytest.raises(MissingKeysError):
            vp = VercelPublisher(vercel_config, web_base_path)

    def test__no_name_raises(self, vercel_config: dict, web_base_path: Path):
        # Arrange
        vercel_config.pop("project_name")

        # Act
        with pytest.raises(MissingKeysError):
            vp = VercelPublisher(vercel_config, web_base_path)

    def test__verification_fail_raises(
        self, vercel_config: dict, web_base_path: Path
    ):
        # Arrange
        vercel_config["project_name"] = "please_fail"

        # Act
        with pytest.raises(VercelProjectVerificationError):
            vp = VercelPublisher(vercel_config, web_base_path)


class Test__Manifest:
    def test__load_existing(self, patched_publisher: VercelPublisher):
        # Arrange
        test_data = {"x": 100, "y": 1000}
        with open(patched_publisher.manifest_filepath, "w+") as f:
            json.dump(test_data, f)

        # Act
        manifest = patched_publisher.load_manifest()

        # Assert
        assert set(manifest.keys()) == set(["x", "y"])

    def test__missing_loads_empty(self, patched_publisher: VercelPublisher):
        # Arrange
        assert not patched_publisher.manifest_filepath.exists()

        # Act
        manifest = patched_publisher.load_manifest()

        # Assert
        assert set(manifest) == set()

    def test__write_manifest(self, patched_publisher: VercelPublisher):
        # Arrange
        data = {"x": 100, "y": 1000}

        # Act
        patched_publisher.write_manifest(data)

        # Assert
        assert patched_publisher.manifest_filepath.exists()


class Test__GetUploads:

    def test__get_uploads(
        self, patched_publisher: VercelPublisher, web_base_path: Path
    ):
        # Arrange
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["Line1"])

        # Act
        upload_payloads = patched_publisher.get_upload_payloads()

        # Assert
        assert isinstance(upload_payloads, dict)
        assert set(upload_payloads) == set(["file01.txt"])

        file01_payload = upload_payloads["file01.txt"]
        assert isinstance(file01_payload, dict)
        assert set(file01_payload.keys()) == set(["file", "sha", "size", "data"])
        assert isinstance(file01_payload["file"], str)
        assert isinstance(file01_payload["sha"], str)
        assert isinstance(file01_payload["size"], int)
        assert isinstance(file01_payload["data"], bytes)

    def test__skip_unmodified(
        self, patched_publisher: VercelPublisher, web_base_path: Path
    ):
        # Arrange
        # Write a file and make sure it's in the manifest
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["Line1"])
        payloads = patched_publisher.get_upload_payloads()
        payloads["file01.txt"].pop("data")
        patched_publisher.write_manifest(payloads)
        # Write the same again, and check it's not updated.
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["Line1"])

        # Act
        new_payloads = patched_publisher.get_upload_payloads()

        # Assert
        assert set(new_payloads) == set()  # Nothing to upload!

    def test__include_modified(
        self, patched_publisher: VercelPublisher, web_base_path: Path
    ):
        # Arrange

        # Write a file and make sure it's in the manifest
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["Line1"])
        payloads = patched_publisher.get_upload_payloads()
        payloads["file01.txt"].pop("data")
        patched_publisher.write_manifest(payloads)
        # Write the same again to check it's not updated.
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["Line1", "Extra line"])

        # Act
        new_payloads = patched_publisher.get_upload_payloads()

        # Assert
        assert set(new_payloads) == set(["file01.txt"])  # Nothing to upload!

    def test__get_new_files(
        self, patched_publisher: VercelPublisher, web_base_path: Path
    ):
        # Arrange

        # Write a file and make sure it's in the manifest
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["Line1"])
        payloads = patched_publisher.get_upload_payloads()
        payloads["file01.txt"].pop("data")
        patched_publisher.write_manifest(payloads)
        # Write the same again to check it's not updated.
        with open(web_base_path / "file02.txt", "w+") as f:
            f.writelines(["line in other file"])

        # Act
        new_payloads = patched_publisher.get_upload_payloads()

        # Assert
        assert set(new_payloads) == set(["file02.txt"])


class Test__UploadModifiedFiles:
    def test__upload_modified(
        self, patched_publisher: VercelPublisher, web_base_path: Path
    ):
        # Arrange
        # Write a file and make sure it's in the manifest
        assert not patched_publisher.manifest_filepath.exists()
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["line1"])

        # Act
        success, missing, failed = patched_publisher.upload_modified_files()

        # Assert
        assert set(success) == set(["file01.txt"])

        assert patched_publisher.manifest_filepath.exists()

    def test__no_manifest_record_failed_files(
        self, patched_publisher: VercelPublisher, web_base_path: Path
    ):
        # Arrange
        fpath = web_base_path / "file01.txt"
        with open(fpath, "w+") as f:
            f.writelines(["line1"])
        success_sha = hashlib.sha1(fpath.read_bytes()).hexdigest()
        patched_publisher.upload_modified_files()
        # Write to the same file again, but tell it to fail.
        with open(fpath, "w+") as f:
            f.writelines(["please fail"])
        failed_sha = hashlib.sha1(fpath.read_bytes()).hexdigest()

        # Act
        success, missing, failed = patched_publisher.upload_modified_files()

        # Assert
        assert success_sha != ""  # We actually got something
        assert success_sha != failed_sha

        assert set(success) == set()
        assert set(failed) == set(["file01.txt"])
        new_manifest = patched_publisher.load_manifest()
        assert new_manifest["file01.txt"]["sha"] == success_sha
        assert new_manifest["file01.txt"]["sha"] != failed_sha  # a bit silly


class Test__Deployment:
    def test__deploy(self, patched_publisher: VercelPublisher, web_base_path: Path):
        # Arrange
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["line1"])
        patched_publisher.upload_modified_files()

        # Act
        resp = patched_publisher.deploy()

        # Assert
        assert resp.status_code == 200  # Not really sure how to test this one.


class Test__DeleteOldDeployments:

    def test__keep_only_latest(
        self,
        patched_publisher: VercelPublisher,
        monkeypatch: pytest.MonkeyPatch,
        t_fixed: Time,
    ):
        # Arrage
        def mock_deployments():
            t0_unixms = t_fixed.unix * 1000.0
            dt = 30.0 * 60.0 * 1000.0 # 30 min * 60 sec * 1000ms
            dpls = [
                {"uid": f"dpl_{ii:03d}", "created": (t0_unixms + ii * dt)}
                for ii in range(5)
            ]
            return dpls
    
        monkeypatch.setattr(
            patched_publisher.vercel_client, "get_deployment_history", mock_deployments
        )
        patched_publisher.config["max_deployments"] = 3

        # Act
        success, failed = patched_publisher.cleanup_old_deployments()

        # Assert
        assert set(success) == set([f"dpl_000", "dpl_001"]) # The oldest!
        assert set(failed) == set()

    def test__quit_after_failures(
        self,
        patched_publisher: VercelPublisher,
        monkeypatch: pytest.MonkeyPatch,
        t_fixed: Time,
    ):
        # Arrage
        def mock_deployments():
            t0_unixms = t_fixed.unix * 1000.0
            dt = 30.0 * 60.0 * 1000.0 # 30 min * 60 sec * 1000ms
            dpls = [
                {"uid": f"dpl_fail_{ii:03}", "created": (t0_unixms + ii * dt)}
                for ii in range(10)
            ]
            return dpls
    
        monkeypatch.setattr(
            patched_publisher.vercel_client, "get_deployment_history", mock_deployments
        )
        patched_publisher.config["max_failed_cleanups"] = 2

        # Act
        success, failed = patched_publisher.cleanup_old_deployments()

        # Assert
        assert set(success) == set()
        assert set(failed) == set(["dpl_fail_000", "dpl_fail_001"])



class Test__Publish:
    def test__publish_writes_manifest(
        self, patched_publisher: VercelPublisher, web_base_path: Path
    ):
        # Arrange
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["line1"])

        # Act
        patched_publisher.publish()

        # Assert
        assert patched_publisher.manifest_filepath.exists()

    def test__publish_returns_true_then_false(
        self, patched_publisher: VercelPublisher, web_base_path: Path
    ):
        # Arrange
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["line1"])

        # Act
        published_first = patched_publisher.publish()
        published_second = patched_publisher.publish()

        # Assert
        assert published_first
        assert not published_second  # Inside publish_interval

    def test__failed_deployment_raises(
        self, patched_publisher: VercelPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def failing_post(*args, **kwargs):
            resp = MockResponse()
            resp.status_code = 400
            resp.reason = "Failure requested"
            return resp

        monkeypatch.setattr(requests.Session, "post", failing_post)

        # Act
        with pytest.raises(requests.HTTPError):
            patched_publisher.publish()

        # Assert
        assert patched_publisher.last_publish_time > 0.0  # Still backs off.


class Test__Registered:
    def test__vercel_publisher_registered(self):
        # Assert
        assert publisher_registry.get("vercel") is VercelPublisher


class Test__PerformAllPublisherTasks:
    @pytest.fixture(autouse=True)
    def no_deployment_history(
        self, patched_publisher: VercelPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(
            patched_publisher.vercel_client, "get_deployment_history", lambda: []
        )

    def test__no_direct_deployment(self, patched_publisher: VercelPublisher):
        # Act
        result = patched_publisher.perform_all_publisher_tasks()

        # Assert
        assert isinstance(result, PublisherResult)
        assert result.name == "vercel"
        assert result.success
        assert not result.published  # use_direct_deployment is False by default

    def test__direct_deployment(self, patched_publisher: VercelPublisher):
        # Arrange
        patched_publisher.config["use_direct_deployment"] = True

        # Act
        result = patched_publisher.perform_all_publisher_tasks()

        # Assert
        assert result.success
        assert result.published

    def test__connection_error_gives_failed_result(
        self, patched_publisher: VercelPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def cause_exception(*args, **kwargs):
            raise requests.ConnectionError("no network")

        monkeypatch.setattr(
            patched_publisher.vercel_client, "get_deployment_history", cause_exception
        )

        # Act
        result = patched_publisher.perform_all_publisher_tasks()

        # Assert
        assert not result.success
        assert isinstance(result.exc, requests.ConnectionError)


class Test__VercelClient:
    def test__upload_single_file_own_session(
        self, patched_publisher: VercelPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        closed_sessions = []

        def record_close(self):
            closed_sessions.append(self)

        monkeypatch.setattr(requests.Session, "close", record_close)
        payload = {"file": "file01.txt", "sha": "abc123", "data": b"line1"}

        # Act
        response = patched_publisher.vercel_client.upload_single_file(payload)

        # Assert
        assert response.status_code == 200
        assert len(closed_sessions) == 1  # Made its own session, and closed it.

    def test__deployment_history_follows_pages(
        self, patched_publisher: VercelPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        requested_params = []

        def mock_get_pages(self, url: str, params: dict = None, **kwargs):
            requested_params.append(dict(params))  # copy: the dict is re-used!
            if "until" not in params:
                page = {"deployments": [{"uid": "a"}, {"uid": "b"}]}
                page["pagination"] = {"next": 1234}
            else:
                page = {"deployments": [{"uid": "c"}], "pagination": {"next": None}}
            resp = MockResponse()
            resp.status_code = 200
            resp._content = json.dumps(page).encode()
            return resp

        monkeypatch.setattr(requests.Session, "get", mock_get_pages)

        # Act
        records = patched_publisher.vercel_client.get_deployment_history()

        # Assert
        assert [record["uid"] for record in records] == ["a", "b", "c"]
        assert "until" not in requested_params[0]
        assert requested_params[1]["until"] == 1234

    def test__deployment_history_failure_raises(
        self, patched_publisher: VercelPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def mock_get_fails(self, url: str, **kwargs):
            resp = MockResponse()
            resp.status_code = 500
            resp.reason = "Failure requested"
            return resp

        monkeypatch.setattr(requests.Session, "get", mock_get_fails)

        # Act
        with pytest.raises(requests.HTTPError):
            patched_publisher.vercel_client.get_deployment_history()


class Test__CleanupSkipsAndFailures:
    def test__cleanup_skipped_within_interval(
        self, patched_publisher: VercelPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        history_requests = []

        def mock_deployments():
            history_requests.append(1)
            return []

        monkeypatch.setattr(
            patched_publisher.vercel_client, "get_deployment_history", mock_deployments
        )
        patched_publisher.cleanup_old_deployments()

        # Act
        success, failed = patched_publisher.cleanup_old_deployments()

        # Assert
        assert (success, failed) == ([], [])
        assert len(history_requests) == 1  # Second call did not ask for history

    def test__history_http_error_returns_empty(
        self, patched_publisher: VercelPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def cause_exception():
            raise requests.HTTPError("history failed")

        monkeypatch.setattr(
            patched_publisher.vercel_client, "get_deployment_history", cause_exception
        )

        # Act
        success, failed = patched_publisher.cleanup_old_deployments()

        # Assert
        assert (success, failed) == ([], [])


class Test__UploadStopsWhenUnsafe:
    def test__no_uploads_when_tracker_unsafe(
        self,
        patched_publisher: VercelPublisher,
        web_base_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        with open(web_base_path / "file01.txt", "w+") as f:
            f.writelines(["line1"])

        def never_safe(self):
            return False

        monkeypatch.setattr(RequestTracker, "safe_to_query", never_safe)
        uploaded = []

        def record_upload(payload, **kwargs):
            uploaded.append(payload)

        monkeypatch.setattr(
            patched_publisher.vercel_client, "upload_single_file", record_upload
        )

        # Act
        success, missing, failed = patched_publisher.upload_modified_files()

        # Assert
        assert uploaded == []  # Stopped before the first upload
        assert set(success) == set()
