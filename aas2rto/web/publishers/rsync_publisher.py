from __future__ import annotations

import copy
import shlex
import shutil
import socket
import subprocess
import time
from logging import getLogger
from pathlib import Path

from aas2rto.exc import ConfigError
from aas2rto.utils.config import check_unexpected_config_keys, check_missing_config_keys
from aas2rto.web.publishers.base import BasePublisher
from aas2rto.web.publishers.registry import publisher_registry
from aas2rto.web.publishers.result import PublisherResult

logger = getLogger("rsync_publisher")


class RsyncConnectionError(Exception):
    pass


@publisher_registry.register()
class RsyncPublisher(BasePublisher):
    """Copy the static web pages to a remote (or local) directory with rsync.

    `remote_destination` is anything rsync accepts as a destination over ssh:
    'host:path', 'user@host:path', or a local path. 'host' can be an alias from
    your ssh config file, which is also where any 'exotic' ssh settings belong.
    rsync daemon destinations ('host::module', 'rsync://...') are not supported.
    """

    name = "rsync"

    default_config = {
        "publish_interval": 1800.0,
        "ssh_key_path": None,  # None: don't pass '-i' (ssh config/defaults apply)
        "ssh_port": None,  # None: don't pass '-p' (ssh config/defaults apply)
        "ssh_config_path": None,  # None: ssh reads ~/.ssh/config as normal
        "io_timeout_seconds": 60,
        "delete_extraneous_files": False,
        "keep_partial_files": False,
        "verify_connection": True,
        "rsync_executable": "rsync",
    }
    required_rsync_parameters = ("remote_destination",)
    expected_config_parameters = (*required_rsync_parameters, *default_config.keys())

    def __init__(self, config: dict, web_base_path: Path):

        self.config = copy.deepcopy(self.default_config)
        self.config.update(config)

        config_name = f"web.static_pages.publishers.{self.name}"
        check_unexpected_config_keys(
            self.config,
            self.expected_config_parameters,
            name=config_name,
            raise_exc=True,
        )
        check_missing_config_keys(
            self.config,
            self.required_rsync_parameters,
            name=config_name,
            raise_exc=True,
        )

        remote_destination: str = self.config["remote_destination"]
        if "::" in remote_destination or remote_destination.startswith("rsync://"):
            msg = (
                f"rsync daemon destinations are not supported: '{remote_destination}'"
                "\n    use 'host:path' (rsync over ssh) or a local path."
            )
            raise ConfigError(msg)

        rsync_executable = self.config["rsync_executable"]
        if shutil.which(rsync_executable) is None:
            raise FileNotFoundError(f"Cannot find '{rsync_executable}' on PATH")

        self.ssh_key_path = self.expand_existing_path("ssh_key_path")
        self.ssh_config_path = self.expand_existing_path("ssh_config_path")
        if self.ssh_key_path is not None and self.ssh_config_path is not None:
            msg = (
                f"both ssh_key_path and ssh_config_path are set: ssh tries "
                f"'{self.ssh_key_path}' first, then any IdentityFile in "
                f"'{self.ssh_config_path}' for this host."
            )
            logger.warning(msg)

        self.web_base_path = Path(web_base_path)
        self.remote_host = self.parse_remote_host(remote_destination)
        self.last_publish_time = 0.0

        self.prepare_destination()  # Subclass hook: runs before verify_connection.
        if self.config["verify_connection"]:
            self.verify_connection()

    def prepare_destination(self) -> None:
        """Hook for subclasses to check/set up their destination during __init__,
        before verify_connection() runs. Nothing to do for plain rsync."""
        pass

    def expand_existing_path(self, config_key: str) -> Path | None:
        path = self.config[config_key]
        if path is None:
            return None
        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"rsync config {config_key}: no file at {path}")
        return path

    @staticmethod
    def parse_remote_host(remote_destination: str) -> str | None:
        """'user@host:path' -> 'host'. Local paths -> None.
        Same rule as rsync: remote if there is a ':' before the first '/'."""
        host_part, separator, _ = remote_destination.partition(":")
        if not separator or "/" in host_part:
            return None
        return host_part.rsplit("@", 1)[-1]  # remove any 'user@'

    def build_ssh_options(self) -> list[str]:
        """Options shared by `ssh -G` and the ssh command rsync uses."""
        ssh_options = []
        if self.config["ssh_port"] is not None:
            ssh_options += ["-p", str(self.config["ssh_port"])]
        if self.ssh_config_path is not None:
            ssh_options += ["-F", str(self.ssh_config_path)]
        return ssh_options

    def build_ssh_command(self) -> str | None:
        """The '--rsh' string for rsync. None for local destinations."""
        if self.remote_host is None:
            return None
        ssh_command = [
            "ssh",
            "-o",
            "BatchMode=yes",  # Never prompt (password, passphrase...): fail instead.
            "-o",
            f"ConnectTimeout={self.config['io_timeout_seconds']}",
        ]
        if self.ssh_key_path is not None:
            ssh_command += ["-i", str(self.ssh_key_path), "-o", "IdentitiesOnly=yes"]
        ssh_command += self.build_ssh_options()
        # rsync splits '--rsh' on whitespace (respecting quotes), so quote each part.
        return " ".join(shlex.quote(part) for part in ssh_command)

    def build_rsync_command(
        self, dry_run: bool = False, list_only: bool = False
    ) -> list[str]:
        rsync_command = [
            self.config["rsync_executable"],
            f"--timeout={self.config['io_timeout_seconds']}",
        ]
        ssh_command = self.build_ssh_command()
        if ssh_command is not None:
            rsync_command += ["--rsh", ssh_command]

        if list_only:
            # Only check that we can connect, and that the destination exists.
            return rsync_command + ["--list-only", self.config["remote_destination"]]

        rsync_command.append("--archive")
        if self.config["keep_partial_files"]:
            rsync_command.append("--partial")
        if self.config["delete_extraneous_files"]:
            rsync_command.append("--delete")
        if dry_run:
            rsync_command.append("--dry-run")
        # Trailing slash: copy the CONTENTS of web_base_path, not the directory itself.
        rsync_command += [f"{self.web_base_path}/", self.config["remote_destination"]]
        return rsync_command

    def resolve_ssh_target(self) -> tuple[str, int]:
        """Ask ssh which hostname and port it would really connect to,
        after applying the ssh config file (eg. for a 'Host example_remote' alias).
        `ssh -G` prints the config, it does not connect."""
        ssh_config_command = ["ssh", "-G", *self.build_ssh_options(), self.remote_host]
        completed_process = subprocess.run(
            ssh_config_command, capture_output=True, text=True, check=True
        )
        resolved = {}
        for line in completed_process.stdout.splitlines():
            key, _, value = line.partition(" ")
            if key in ("hostname", "port"):
                resolved[key] = value.strip()
        hostname = resolved.get("hostname", self.remote_host)
        port = int(resolved.get("port", 22))
        return hostname, port

    def check_host_reachable(self) -> bool:
        """Plain TCP connection to the host/port ssh would use. Local: always True.
        Logs a warning (does not raise) if unreachable."""
        if self.remote_host is None:
            return True
        hostname, port = self.resolve_ssh_target()
        timeout = self.config["io_timeout_seconds"]
        try:
            with socket.create_connection((hostname, port), timeout=timeout):
                pass
        except OSError as e:  # Includes DNS failure (socket.gaierror)
            msg = (
                f"cannot reach {hostname}:{port} ({type(e).__name__}: {e}).\n"
                "    Skipping verification: check the host name if this persists."
            )
            logger.warning(msg)
            return False
        return True

    def verify_connection(self) -> bool:
        """Raise RsyncConnectionError if rsync cannot reach the destination for a
        CONFIG reason (keys, host key, path...). Only warn if the host is simply
        unreachable (eg. network not up yet at boot): the main loop will retry."""

        if not self.check_host_reachable():
            return False

        rsync_command = self.build_rsync_command(list_only=True)
        completed_process = subprocess.run(
            rsync_command, capture_output=True, text=True
        )
        if completed_process.returncode != 0:
            msg = (
                f"rsync cannot list '{self.config['remote_destination']}' "
                f"(exit {completed_process.returncode}):\n"
                f"    {completed_process.stderr.strip()}\n"
                "If 'Host key verification failed': run `ssh <host>` once by hand.\n"
                "If 'Permission denied': check ssh_key_path / your ssh config."
            )
            logger.error(msg)
            raise RsyncConnectionError(msg)
        return True

    def publish(self) -> bool:
        publish_interval = self.config["publish_interval"]
        time_since_publish = time.time() - self.last_publish_time
        if time_since_publish < publish_interval:
            msg = (
                f"skip {self.name} publish: {time_since_publish:.1f}s<{publish_interval:.1f}"
                " required"
            )
            logger.info(msg)
            return False

        logger.info(f"start {self.name} publish")
        try:
            self.transfer()  # Errors are caught in perform_all_publisher_tasks()
        finally:
            # Set even on failure: back off for publish_interval before retrying.
            self.last_publish_time = time.time()  # NOT perf_counter, resets at boot.
        return True

    def transfer(self) -> None:
        """Run rsync. Raises CalledProcessError if rsync fails."""
        subprocess.run(
            self.build_rsync_command(), capture_output=True, text=True, check=True
        )

    def perform_all_publisher_tasks(self) -> PublisherResult:
        try:
            published = self.publish()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            msg = f"{self.name} publish failed: {e}\n    {e.stderr}"
            logger.error(msg)
            return PublisherResult(name=self.name, success=False, exc=e, detail=msg)

        detail = None if published else "skip: publish_interval not elapsed"
        return PublisherResult(
            name=self.name, success=True, published=published, detail=detail
        )
