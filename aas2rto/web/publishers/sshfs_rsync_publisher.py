from __future__ import annotations

import contextlib
import shutil
import subprocess
import sys
from logging import getLogger
from pathlib import Path

from aas2rto.exc import ConfigError
from aas2rto.web.publishers.base_ssh_publisher import PublisherConnectionError
from aas2rto.web.publishers.registry import publisher_registry
from aas2rto.web.publishers.rsync_publisher import RsyncPublisher

logger = getLogger("sshfs_rsync_publisher")


@publisher_registry.register()
class SshfsRsyncPublisher(RsyncPublisher):
    """For servers that only allow SFTP (no rsync over ssh).

    Each publish mounts `remote_destination` at `sshfs_mount_path` with sshfs,
    rsyncs to the (local) mount, then unmounts. No mount outlives a publish, so
    there is never a stale mount for the main loop to trip over.

    `ssh_key_path`, `ssh_port` and `ssh_config_path` apply to sshfs.
    """

    name = "rsync_sshfs"

    default_config = {
        **RsyncPublisher.default_config,
        "sshfs_executable": "sshfs",
    }
    required_config_parameters = ("remote_destination", "sshfs_mount_path")
    config_comments = {
        **RsyncPublisher.config_comments,
        "remote_destination": "'[user@]host:path'. host can be an ssh alias",
        "sshfs_mount_path": "Empty local directory to mount the remote at",
        "sshfs_executable": "sshfs command, or the path to it",
    }

    def prepare_destination(self) -> None:
        super().prepare_destination()  # rsync on PATH, no daemon destination
        if self.remote_host is None:
            msg = (
                f"{self.name} remote_destination must be remote ('host:path'), "
                f"not '{self.config['remote_destination']}'"
            )
            raise ConfigError(msg)

        self.check_executable_on_path(self.config["sshfs_executable"])
        self.unmount_command = self.find_unmount_command()

        self.sshfs_mount_path = Path(self.config["sshfs_mount_path"]).expanduser()
        if not self.sshfs_mount_path.is_dir():
            msg = f"sshfs_mount_path is not an existing directory: {self.sshfs_mount_path}"
            raise FileNotFoundError(msg)
        if self.sshfs_mount_path.is_mount():
            return  # Leftover mount from a crash: mounted_remote() will unmount it.
        try:
            mount_path_contents = list(self.sshfs_mount_path.iterdir())
        except OSError:
            # A stale sshfs mount ("Transport endpoint is not connected")
            logger.warning(f"unmounting stale mount at {self.sshfs_mount_path}")
            self.unmount_remote(check=False)
            mount_path_contents = list(self.sshfs_mount_path.iterdir())
        if mount_path_contents:
            # An empty directory is required: rsync would otherwise write locally
            # into it if a mount ever silently failed.
            msg = (
                f"sshfs_mount_path must be an empty directory: {self.sshfs_mount_path}"
            )
            raise ConfigError(msg)

    @staticmethod
    def find_unmount_command() -> list[str]:
        for executable in ("fusermount3", "fusermount"):  # Linux, FUSE 3 then 2
            if shutil.which(executable) is not None:
                return [executable, "-u"]
        if sys.platform == "darwin" and shutil.which("umount") is not None:
            return ["umount"]
        msg = "Cannot find 'fusermount3', 'fusermount' (Linux) or 'umount' (macOS)"
        raise FileNotFoundError(msg)

    def build_sshfs_command(self) -> list[str]:
        sshfs_command = [
            self.config["sshfs_executable"],
            self.config["remote_destination"],
            str(self.sshfs_mount_path),
            "-o",
            "BatchMode=yes",  # Never prompt (password, passphrase...): fail instead.
            "-o",
            f"ConnectTimeout={self.config['io_timeout_seconds']}",
            "-o",
            "reconnect",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
        ]
        if self.ssh_key_path is not None:
            sshfs_command += [
                "-o",
                f"IdentityFile={self.ssh_key_path}",
                "-o",
                "IdentitiesOnly=yes",
            ]
        # No shell is involved (list of args), so paths with spaces need no quoting.
        return sshfs_command + self.build_ssh_options()  # -p and -F

    def build_rsync_command(
        self, dry_run: bool = False, list_only: bool = False
    ) -> list[str]:
        """rsync to the LOCAL mount: no '--rsh'.
        No '--archive': an SFTP server will not let us set owner/group."""
        mount_destination = f"{self.sshfs_mount_path}/"
        rsync_command = [
            self.config["rsync_executable"],
            f"--timeout={self.config['io_timeout_seconds']}",
        ]
        if list_only:
            return rsync_command + ["--list-only", mount_destination]

        rsync_command += ["--recursive", "--links", "--times"]
        if self.config["keep_partial_files"]:
            rsync_command.append("--partial")
        if self.config["delete_extraneous_files"]:
            rsync_command.append("--delete")
        if dry_run:
            rsync_command.append("--dry-run")
        rsync_command += [f"{self.web_base_path}/", mount_destination]
        return rsync_command

    def unmount_remote(self, check: bool = True) -> None:
        subprocess.run(
            [*self.unmount_command, str(self.sshfs_mount_path)],
            capture_output=True,
            text=True,
            check=check,
        )

    @contextlib.contextmanager
    def mounted_remote(self):
        if self.sshfs_mount_path.is_mount():
            logger.warning(f"unmounting leftover mount at {self.sshfs_mount_path}")
            self.unmount_remote(check=False)

        subprocess.run(
            self.build_sshfs_command(),
            capture_output=True,
            text=True,
            check=True,
            timeout=2 * self.config["io_timeout_seconds"],  # Connect + authenticate
        )
        try:
            yield self.sshfs_mount_path
        except BaseException:
            # Don't let an unmount failure hide the original (eg. rsync) error.
            self.unmount_remote(check=False)
            raise
        self.unmount_remote()

    def check_destination(self) -> None:
        """Can we mount, list and unmount the remote directory?"""
        try:
            with self.mounted_remote() as mount_path:
                list(mount_path.iterdir())
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
            stderr = getattr(e, "stderr", None) or ""
            msg = (
                f"cannot mount '{self.config['remote_destination']}' with sshfs:\n"
                f"    {type(e).__name__}: {e}\n    {stderr.strip()}\n"
                "If 'Host key verification failed': run `ssh <host>` once by hand.\n"
                "If 'Permission denied': check ssh_key_path / your ssh config."
            )
            logger.error(msg)
            raise PublisherConnectionError(msg)

    def transfer(self) -> None:
        with self.mounted_remote():
            super().transfer()
