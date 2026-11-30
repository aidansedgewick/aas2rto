import datetime
import hashlib
import json
import requests
import time
import tqdm
from logging import getLogger
from pathlib import Path

from aas2rto.exc import MissingKeysError
from aas2rto.utils.config import check_unexpected_config_keys
from aas2rto.utils.transport import RequestTracker
from aas2rto.web.publishers.base import BasePublisher
from aas2rto.web.publishers.registry import publisher_registry
from aas2rto.web.publishers.result import PublisherResult

logger = getLogger(__name__.split(".")[-1])


def _iter_files(site_base: Path):
    for path in site_base.rglob("*"):
        if path.is_file():
            yield path


def _get_file_payload(filepath: Path, rel_path: Path, with_data: bool = True):

    file_data = Path(filepath).read_bytes()
    digest = hashlib.sha1(file_data).hexdigest()
    payload = {
        "file": str(rel_path),
        "sha": digest,
        "size": len(file_data),
    }
    if with_data:
        payload["data"] = file_data
    return payload


class VercelProjectVerificationError(requests.HTTPError):
    pass


class VercelClient:

    vercel_api = "https://api.vercel.com"

    def __init__(
        self, project_token: str, project_name: str, deployment: str = "production"
    ):
        self.project_token = project_token
        self.project_name = project_name
        self.deployment = deployment
        self.logger = getLogger("vercel_client")
        self.default_headers = {"Authorization": f"Bearer {self.project_token}"}

    def verify_project_exists(self):
        headers = {
            "Authorization": f"Bearer {self.project_token}",
            "Content-Type": "application/json",
        }
        url = f"{self.vercel_api}/v9/projects/{self.project_name}"
        with requests.Session() as session:
            session.headers.update(headers)
            response: requests.Response = session.get(url, headers=headers)

        try:
            response.raise_for_status()
            self.logger.info(f"project '{self.project_name}' verified")
        except requests.HTTPError as e:
            self.logger.error(e)
            msg = (
                f"project '{self.project_name}' verification failed!\n"
                f"    \033[31;1mstatus {response.status_code}: {response.reason}\033[0m\n"
                f"        - check the project name, or\n"
                f"        - create the project at vercel.com/drop, or\n"
                f"        - switch web.static_pages.publishers.vercel.use = False"
            )
            self.logger.error(msg)
            raise VercelProjectVerificationError(msg)

    def upload_single_file(
        self,
        payload: dict[str, str],
        session: requests.Session = None,
        attempt: int = 0,
        max_attempts: int = 3,
    ) -> requests.Response:
        api_url = f"{self.vercel_api}/v2/files"
        is_local_session = session is None  # Ensure session close if not from kwarg
        if session is None:
            session = requests.Session()
            session_headers = {"Authorization": f"Bearer {self.project_token}"}
            session.headers.update(session_headers)

        rel_path = payload["file"]
        data = payload["data"]
        upload_headers = {
            "x-Vercel-Digest": payload["sha"],
            "Content-Length": str(len(data)),
        }
        response: requests.Response = session.post(
            f"{api_url}",
            params={},
            headers=upload_headers,
            data=data,
        )
        if is_local_session:
            session.close()

        try:
            response.raise_for_status()
        except requests.HTTPError as e:
            if attempt < max_attempts:
                msg = (
                    f"upload {rel_path}:\n"
                    f"    failed on attempt {attempt+1}/{max_attempts}"
                )
                self.logger.error(msg)
                attempt_kws = dict(attempt=attempt + 1, max_attempts=max_attempts)
                return self.upload_single_file(payload, session=session, **attempt_kws)
            else:
                raise
        return response

    def deploy(
        self,
        files_array: list[dict],
    ):
        ##== Request deployment
        self.logger.info("request deployment")
        deployment_payload = {
            "name": self.project_name,
            "target": self.deployment,
            "files": files_array,
        }
        deployment_headers = {
            "Authorization": f"Bearer {self.project_token}",
            "Content-Type": "application/json",
        }

        with requests.Session() as session:
            session.headers.update(deployment_headers)
            response: requests.Response = session.post(
                f"{self.vercel_api}/v13/deployments", params={}, json=deployment_payload
            )

        ##== Check status
        self.logger.info(f"deployment status {response.status_code}")
        try:
            response.raise_for_status()
        except requests.HTTPError as e:
            msg = (
                f"deployment failed: status {response.status_code}\n"
                f"    {e}\n    {response.reason}"
            )
            self.logger.error(msg)
        return response

    def get_deployment_history(self, limit: int = 100) -> list[dict]:
        self.logger.info("get vercel deployments")

        url = f"{self.vercel_api}/v7/deployments"

        params = {"limit": limit, "name": self.project_name}

        more_deployments_available = True
        until = None
        deployment_records = []

        with requests.Session() as session:
            session.headers.update(self.default_headers)
            while more_deployments_available:
                if until is not None:
                    params["until"] = until  # pagination param, request next page

                response: requests.Response = session.get(
                    url, headers=self.default_headers, params=params
                )

                response.raise_for_status()

                data = response.json()
                deployments = data["deployments"]

                self.logger.debug(f"Found {len(deployments)}/{limit} deployments")
                deployment_records.extend(deployments)

                until = data["pagination"]["next"]
                if until is None:
                    more_deployments_available = False

        self.logger.info(f"Got {len(deployment_records)} deployment records total")
        return deployment_records

    def delete_deployment(
        self, deployment_id: int, session: requests.Session = None
    ) -> None:
        url = f"{self.vercel_api}/v13/deployments/{deployment_id}"

        is_local_session = session is None  # Ensure session close if not from kwarg
        if session is None:
            session = requests.Session()
            session.headers.update(self.default_headers)

        response: requests.Response = session.delete(url)
        if is_local_session:
            session.close()

        self.logger.debug(f"get response {response} {response.reason}")

        response.raise_for_status()


@publisher_registry.register()
class VercelPublisher(BasePublisher):
    """Does not rely on npm vercel package to avoid dependencies."""

    name = "vercel"

    default_config = {
        "project_token": None,
        "project_name": None,
        "use_direct_deployment": False,
        "deployment_name": "production",
        "manifest_filestem": "vercel_manifest",
        "verify_project": True,
        "max_failed_uploads": 5,
        "max_upload_attempts": 3,
        "publish_interval": 1800.0,
        "max_deployments": 3,
        "max_failed_cleanups": 5,
        "cleanup_interval": 3600.0,
    }
    required_config_parameters = ("project_token", "project_name")
    config_comments = {
        "project_token": "Vercel API token",
        "project_name": "Name of the Vercel project",
        "use_direct_deployment": (
            "Upload and deploy from here. If false, only delete old deployments "
            "(eg. if Vercel deploys from your git repo)"
        ),
        "deployment_name": "Vercel target, eg. 'production'",
        "manifest_filestem": "Name of the JSON record of uploaded files",
        "verify_project": "Check the project exists at start-up",
        "max_failed_uploads": "Stop uploading after this many failed files",
        "max_upload_attempts": "Attempts per file before it counts as failed",
        "publish_interval": "Min time between deployments [s]",
        "max_deployments": "Keep this many deployments, delete older",
        "max_failed_cleanups": "Stop clean-up after this many failed deletes",
        "cleanup_interval": "Min time between clean-ups [s]",
    }

    def __init__(self, config: dict, web_base_path: Path):
        self.config = self.default_config.copy()
        self.config.update(config)
        check_unexpected_config_keys(
            self.config,
            self.default_config,
            name="web.static_pages.publishers.vercel",
            raise_exc=True,
        )

        if self.config["project_token"] is None:
            raise MissingKeysError(f"config web.vercel missing 'project_token'")
        if self.config["project_name"] is None:
            raise MissingKeysError(f"config web.vercel missing 'project_name'")

        self.web_base_path = Path(web_base_path)

        manifest_filename = self.config["manifest_filestem"]
        self.manifest_filepath = self.web_base_path.parent / f"{manifest_filename}.json"

        self.vercel_client = VercelClient(
            self.config["project_token"],
            self.config["project_name"],
            deployment=self.config["deployment_name"],
        )
        if self.config["verify_project"]:
            self.vercel_client.verify_project_exists()

        self.last_publish_time = 0.0
        self.last_deployment_cleanup = 0.0

        self.logger = getLogger("vercel_publisher")

    def load_manifest(self) -> dict[str, dict[str, str]]:
        if self.manifest_filepath.exists():
            with open(self.manifest_filepath, "r") as f:
                return json.load(f)
        return {}

    def write_manifest(self, manifest: dict[str, dict[str, str]]) -> None:
        with open(self.manifest_filepath, "w+") as f:
            json.dump(manifest, f)
        return

    def publish(self) -> bool:

        self.upload_modified_files()  # Better to upload few files each loop.

        publish_interval = self.config["publish_interval"]
        elapsed = time.time() - self.last_publish_time
        if elapsed < publish_interval:
            msg = f"skip vercel publish: {elapsed:.1f}s<{publish_interval:.1f} required"
            self.logger.info(msg)
            return False

        response = self.deploy()
        self.last_publish_time = time.time()  # Set even on failure: back off.
        response.raise_for_status()  # deploy() only logs a failure; raise it here.
        return True

    def deploy(self) -> requests.Response:

        manifest = self.load_manifest()

        files_array = []
        for rel_path, payload in manifest.items():
            clean_payload = payload.copy()
            clean_payload["size"] = int(payload["size"])
            files_array.append(clean_payload)

        # Actual deployment
        return self.vercel_client.deploy(files_array)

    def get_upload_payloads(self, with_data: bool = True):
        vercel_manifest = self.load_manifest()

        skipped = []
        upload_payloads: dict[str, dict[str, str]] = {}
        for filepath in _iter_files(self.web_base_path):
            rel_path = str(filepath.relative_to(self.web_base_path))  # dict key is str
            payload = _get_file_payload(filepath, rel_path, with_data=with_data)

            existing_sha = vercel_manifest.get(rel_path, {}).get("sha", "")
            if payload["sha"] == existing_sha:
                skipped.append(rel_path)
                continue
            upload_payloads[str(rel_path)] = payload
        self.logger.info(f"skip {len(skipped)} unmodified files")
        return upload_payloads

    def upload_modified_files(self):

        upload_payloads = self.get_upload_payloads()  #

        ##== Upload files and pages
        token = self.config["project_token"]
        session_headers = {"Authorization": f"Bearer {token}"}

        qtracker = RequestTracker.start(
            max_failed_queries=self.config["max_failed_uploads"]
        )
        self.logger.info(f"vercel upload {len(upload_payloads)} files")
        manifest_updates = {}
        with requests.Session() as session:
            session.headers.update(session_headers)
            for rel_path, payload in tqdm.tqdm(upload_payloads.items()):
                if not qtracker.safe_to_query():
                    break

                try:
                    self.vercel_client.upload_single_file(
                        payload,
                        session=session,
                        max_attempts=self.config["max_upload_attempts"],
                    )
                except requests.HTTPError as e:
                    qtracker.track_failed(rel_path)
                    continue
                qtracker.track_success(rel_path)
                payload.pop("data")  # don't want to dump data the manifest...
                manifest_updates[rel_path] = payload

        qtracker.log_summary(name="vercel upload")
        self.logger.info("write updated manifest")
        manifest = self.load_manifest()
        manifest.update(manifest_updates)
        self.write_manifest(manifest)
        return qtracker.success, qtracker.missing, qtracker.failed

    def cleanup_old_deployments(self, force: bool = False) -> tuple[list, list]:
        self.logger.info("start deployment clean-up")

        cleanup_interval = self.config["cleanup_interval"]
        elapsed = time.time() - self.last_deployment_cleanup  # perf_c resets on boot!

        if elapsed < cleanup_interval and not force:
            msg = f"skip: {elapsed:.1f}s (<{cleanup_interval}s) since last"
            self.logger.info(msg)
            return [], []

        self.logger.info(f"{elapsed:.1f}s since last clean-up")

        try:
            deployment_records = self.vercel_client.get_deployment_history()
        except requests.HTTPError as e:
            msg = f"Can't get deployment history:\n    {type(e)}: {e}"
            self.logger.error(msg)
            return [], []
        n_deployments = self.config["max_deployments"]

        deployment_records.sort(key=lambda dpl: dpl["created"])
        deployments_to_clear = deployment_records[:-n_deployments]

        qtracker = RequestTracker.start(
            max_failed_queries=self.config["max_failed_cleanups"], max_query_time=60.0
        )
        self.logger.info(f"attempt to clear {len(deployments_to_clear)} deployments")
        for deployment in deployments_to_clear:
            if not qtracker.safe_to_query():
                break

            # Loop in reverse: if starts to fail, we'd prefer to delete the oldest.
            deployment_id = deployment["uid"]
            created = deployment["created"]
            seconds = created / 1000.0
            iso = datetime.datetime.fromtimestamp(seconds).strftime("%Y-%m-%d %H:%M:%S")
            msg = f"del deployment {iso}\n    (id {deployment_id})"
            self.logger.info(msg)
            try:
                self.vercel_client.delete_deployment(deployment_id)
                qtracker.track_success(deployment_id)
            except requests.HTTPError as e:
                msg = f"clearing {deployment_id} failed\n    {type(e)}: {e}"
                self.logger.debug(msg)
                qtracker.track_failed(deployment_id)

        qtracker.log_summary(
            name="vercel deployment clean-up",
            tasks_str="requests",
            data_str="deployments",
        )
        self.last_deployment_cleanup = time.time()
        return qtracker.success, qtracker.failed

    def perform_all_publisher_tasks(self) -> PublisherResult:
        published = False
        try:
            if self.config["use_direct_deployment"]:
                published = self.publish()

            self.cleanup_old_deployments()
        except requests.RequestException as e:
            # HTTPErrors are mostly handled inside; this catches eg. ConnectionError
            msg = f"vercel tasks failed:\n    {type(e).__name__}: {e}"
            self.logger.error(msg)
            return PublisherResult(
                name=self.name, success=False, published=published, exc=e, detail=msg
            )

        return PublisherResult(name=self.name, success=True, published=published)
