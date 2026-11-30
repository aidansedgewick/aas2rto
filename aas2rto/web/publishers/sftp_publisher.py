from __future__ import annotations

import shlex
import subprocess
from logging import getLogger

from aas2rto.exc import ConfigError
from aas2rto.web.publishers.base_ssh_publisher import (
    BaseSshPublisher,
    PublisherConnectionError,
)
from aas2rto.web.publishers.registry import publisher_registry

logger = getLogger("sftp_publisher")


@publisher_registry.register()
class SftpPublisher(BaseSshPublisher):
    """Copy the static web pages to an SFTP-only server with `lftp mirror`.

    `remote_destination` is 'host:path' or 'user@host:path' (path relative to
    the remote home directory unless it starts with '/'). 'host' can be an alias
    from your ssh config file: lftp runs ssh underneath, with our ssh options.
    """

    name = "sftp"

    default_config = {
        **BaseSshPublisher.default_config,
        "delete_extraneous_files": False,
        "lftp_executable": "lftp",
    }
    config_comments = {
        **BaseSshPublisher.config_comments,
        "delete_extraneous_files": "Delete remote files not in the local web dir",
        "lftp_executable": "lftp command, or the path to it",
    }

    def prepare_destination(self) -> None:
        if self.remote_host is None:
            msg = (
                f"{self.name} remote_destination must be remote ('host:path'), "
                f"not '{self.config['remote_destination']}'"
            )
            raise ConfigError(msg)
        self.check_executable_on_path(self.config["lftp_executable"])

        login, _, self.remote_path = self.config["remote_destination"].partition(":")
        self.remote_user = login.rpartition("@")[0] or None  # None: ssh decides

    @staticmethod
    def quote_for_lftp(value: str) -> str:
        """lftp parses its own command line: double quotes, with backslash
        escapes for backslashes and double quotes."""
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    def build_connect_program(self) -> str:
        """The ssh command lftp runs. The user goes here (as '-l'), not in the
        sftp:// URL, so that lftp never asks for a password itself."""
        connect_program = self.build_ssh_command()
        if self.remote_user is not None:
            connect_program += f" -l {shlex.quote(self.remote_user)}"
        return connect_program

    def build_lftp_settings(self) -> list[str]:
        io_timeout_seconds = self.config["io_timeout_seconds"]
        connect_program = self.quote_for_lftp(self.build_connect_program())
        return [
            "set cmd:fail-exit yes",  # Stop at the first failing command (exit != 0)
            "set net:max-retries 2",  # lftp's default retries ~forever: blocks loop
            f"set net:timeout {io_timeout_seconds}",
            "set net:reconnect-interval-base 5",
            f"set sftp:connect-program {connect_program}",
            f"open sftp://{self.remote_host}",
        ]

    def build_lftp_command(self, script_commands: list[str]) -> list[str]:
        # One argument for '-c', no shell involved: lftp does all the parsing.
        lftp_script = "; ".join([*self.build_lftp_settings(), *script_commands])
        return [self.config["lftp_executable"], "-c", lftp_script]

    def build_mirror_command(self, dry_run: bool = False) -> str:
        mirror_command = [
            "mirror",
            "--reverse",  # Upload: local -> remote
            "--only-newer",  # Compare times only: the server may not keep our times
            "--no-perms",  # SFTP servers may refuse chmod
        ]
        if self.config["delete_extraneous_files"]:
            mirror_command.append("--delete")
        if dry_run:
            mirror_command.append("--dry-run")
        # Trailing slash: copy the CONTENTS of web_base_path, not the directory itself.
        mirror_command += [
            self.quote_for_lftp(f"{self.web_base_path}/"),
            self.quote_for_lftp(self.remote_path or "."),
        ]
        return " ".join(mirror_command)

    def check_destination(self) -> None:
        """Can lftp log in and change to the remote directory?"""
        remote_path = self.quote_for_lftp(self.remote_path or ".")
        lftp_command = self.build_lftp_command([f"cd {remote_path}"])
        completed_process = subprocess.run(lftp_command, capture_output=True, text=True)
        if completed_process.returncode != 0:
            msg = (
                f"lftp cannot open '{self.config['remote_destination']}' "
                f"(exit {completed_process.returncode}):\n"
                f"    {completed_process.stderr.strip()}\n"
                "If 'Host key verification failed': run `ssh <host>` once by hand.\n"
                "If 'Permission denied': check ssh_key_path / your ssh config."
            )
            logger.error(msg)
            raise PublisherConnectionError(msg)

    def transfer(self) -> None:
        """Run lftp mirror. Raises CalledProcessError if lftp fails."""
        lftp_command = self.build_lftp_command([self.build_mirror_command()])
        subprocess.run(lftp_command, capture_output=True, text=True, check=True)
