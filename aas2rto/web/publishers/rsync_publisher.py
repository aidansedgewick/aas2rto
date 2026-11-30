from __future__ import annotations

import subprocess
from logging import getLogger

from aas2rto.exc import ConfigError
from aas2rto.web.publishers.base_ssh_publisher import (
    BaseSshPublisher,
    PublisherConnectionError,
)
from aas2rto.web.publishers.registry import publisher_registry

logger = getLogger("rsync_publisher")


@publisher_registry.register()
class RsyncPublisher(BaseSshPublisher):
    """Copy the static web pages to a remote (or local) directory with rsync.

    `remote_destination` is anything rsync accepts as a destination over ssh:
    'host:path', 'user@host:path', or a local path.
    rsync daemon destinations ('host::module', 'rsync://...') are not supported.
    """

    name = "rsync"

    default_config = {
        **BaseSshPublisher.default_config,
        "delete_extraneous_files": False,
        "keep_partial_files": False,
        "rsync_executable": "rsync",
    }
    config_comments = {
        **BaseSshPublisher.config_comments,
        "remote_destination": "'[user@]host:path', or a local path",
        "delete_extraneous_files": "Delete remote files not in the local web dir",
        "keep_partial_files": "Keep partial files to resume (rsync --partial)",
        "rsync_executable": "rsync command, or the path to it",
    }

    def prepare_destination(self) -> None:
        remote_destination: str = self.config["remote_destination"]
        if "::" in remote_destination or remote_destination.startswith("rsync://"):
            msg = (
                f"rsync daemon destinations are not supported: '{remote_destination}'"
                "\n    use 'host:path' (rsync over ssh) or a local path."
            )
            raise ConfigError(msg)
        self.check_executable_on_path(self.config["rsync_executable"])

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

    def check_destination(self) -> None:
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
            raise PublisherConnectionError(msg)

    def transfer(self) -> None:
        """Run rsync. Raises CalledProcessError if rsync fails."""
        subprocess.run(
            self.build_rsync_command(), capture_output=True, text=True, check=True
        )
