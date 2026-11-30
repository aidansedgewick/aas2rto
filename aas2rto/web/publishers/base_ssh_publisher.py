from __future__ import annotations

import abc
import copy
import shlex
import shutil
import socket
import subprocess
import time
from logging import getLogger
from pathlib import Path

from aas2rto.utils.config import check_unexpected_config_keys, check_missing_config_keys
from aas2rto.web.publishers.base import BasePublisher
from aas2rto.web.publishers.result import PublisherResult

logger = getLogger("ssh_publisher")


class PublisherConnectionError(Exception):
    pass


class BaseSshPublisher(BasePublisher):
    """The shared parts of publishers that copy files over ssh (rsync, sftp...).

    Abstract (no `name`, `transfer()` or `check_destination()`), so it can't be
    registered: subclasses provide those.

    `remote_destination` is 'host:path' or 'user@host:path'. 'host' can be an alias
    from your ssh config file, which is also where any 'exotic' ssh settings belong.
    Subclasses may also accept local paths (see `parse_remote_host()`).
    """

    default_config = {
        "publish_interval": 1800.0,
        "ssh_key_path": None,  # None: don't pass '-i' (ssh config/defaults apply)
        "ssh_port": None,  # None: don't pass '-p' (ssh config/defaults apply)
        "ssh_config_path": None,  # None: ssh reads ~/.ssh/config as normal
        "io_timeout_seconds": 60,
        "verify_connection": True,
    }
    required_config_parameters = ("remote_destination",)
    config_comments = {
        "remote_destination": "'[user@]host:path'. host can be an ssh alias",
        "publish_interval": "Min time between publishes [s]",
        "ssh_key_path": "Private key. If null, ssh config/defaults apply",
        "ssh_port": "If null, ssh config/defaults apply",
        "ssh_config_path": "If null, ssh reads ~/.ssh/config",
        "io_timeout_seconds": "Give up on connecting or a stalled transfer [s]",
        "verify_connection": "Check the destination works at start-up",
    }

    def __init__(self, config: dict, web_base_path: Path):

        self.config = copy.deepcopy(self.default_config)
        self.config.update(config)

        config_name = f"web.static_pages.publishers.{self.name}"
        expected_config_parameters = (
            *self.required_config_parameters,
            *self.default_config.keys(),
        )
        check_unexpected_config_keys(
            self.config,
            expected_config_parameters,
            name=config_name,
            raise_exc=True,
        )
        check_missing_config_keys(
            self.config,
            self.required_config_parameters,
            name=config_name,
            raise_exc=True,
        )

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
        self.remote_host = self.parse_remote_host(self.config["remote_destination"])
        self.last_publish_time = 0.0

        self.prepare_destination()  # Subclass hook: runs before verify_connection.
        if self.config["verify_connection"]:
            self.verify_connection()

    # === Hooks and abstract methods for subclasses

    def prepare_destination(self) -> None:
        """Hook for subclasses to check/set up their destination during __init__,
        before verify_connection() runs (eg. check executables are on PATH)."""
        pass

    @abc.abstractmethod
    def check_destination(self) -> None:
        """Called by verify_connection() once the host is known to be reachable.
        Raise PublisherConnectionError if the destination can't be used."""

    @abc.abstractmethod
    def transfer(self) -> None:
        """Copy web_base_path to the destination. Raise CalledProcessError (or
        TimeoutExpired) on failure: caught in perform_all_publisher_tasks()."""

    # === Config helpers

    @staticmethod
    def check_executable_on_path(executable: str) -> None:
        if shutil.which(executable) is None:
            raise FileNotFoundError(f"Cannot find '{executable}' on PATH")

    def expand_existing_path(self, config_key: str) -> Path | None:
        path = self.config[config_key]
        if path is None:
            return None
        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(
                f"{self.name} config {config_key}: no file at {path}"
            )
        return path

    @staticmethod
    def parse_remote_host(remote_destination: str) -> str | None:
        """'user@host:path' -> 'host'. Local paths -> None.
        Same rule as rsync: remote if there is a ':' before the first '/'."""
        host_part, separator, _ = remote_destination.partition(":")
        if not separator or "/" in host_part:
            return None
        return host_part.rsplit("@", 1)[-1]  # remove any 'user@'

    # === ssh commands

    def build_ssh_options(self) -> list[str]:
        """Options shared by `ssh -G` and the ssh command the transfer uses."""
        ssh_options = []
        if self.config["ssh_port"] is not None:
            ssh_options += ["-p", str(self.config["ssh_port"])]
        if self.ssh_config_path is not None:
            ssh_options += ["-F", str(self.ssh_config_path)]
        return ssh_options

    def build_ssh_command(self) -> str | None:
        """ssh command as one string, for tools that take one (rsync's '--rsh',
        lftp's 'sftp:connect-program'). None for local destinations."""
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
        # The string is split again (respecting quotes), so quote each part.
        return " ".join(shlex.quote(part) for part in ssh_command)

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

    # === Verification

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
        """Raise PublisherConnectionError if the destination can't be used for a
        CONFIG reason (keys, host key, path...). Only warn if the host is simply
        unreachable (eg. network not up yet at boot): the main loop will retry."""
        if not self.check_host_reachable():
            return False
        self.check_destination()
        return True

    # === Publishing

    def publish(self) -> bool:
        publish_interval = self.config["publish_interval"]
        time_since_publish = time.time() - self.last_publish_time
        if time_since_publish < publish_interval:
            msg = (
                f"skip {self.name} publish: "
                f"{time_since_publish:.1f}s<{publish_interval:.1f} required"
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
