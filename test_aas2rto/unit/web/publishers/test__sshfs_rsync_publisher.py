import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from aas2rto.exc import ConfigError, MissingKeysError
from aas2rto.web.publishers.registry import publisher_registry
from aas2rto.web.publishers.result import PublisherResult
from aas2rto.web.publishers.base_ssh_publisher import PublisherConnectionError
from aas2rto.web.publishers.sshfs_rsync_publisher import SshfsRsyncPublisher

# subprocess.run is patched in test_aas2rto/conftest.py: no real sshfs/rsync runs.


class PatchedSubprocessRun:
    """Replaces subprocess.run in these tests.

    Records every command it is given (in `self.commands`), and returns a canned
    result instead of running anything: fake `ssh -G` output, or a failure
    (`returncode`, `stderr`) for commands starting with `failing_executable`.
    """

    def __init__(
        self,
        failing_executable: str = None,
        returncode: int = 1,
        stderr: str = "",
        ssh_g_stdout: str = "hostname io.example.com\nport 22\n",
    ):
        self.commands: list[list[str]] = []
        self.failing_executable = failing_executable
        self.returncode = returncode
        self.stderr = stderr
        self.ssh_g_stdout = ssh_g_stdout

    @property
    def executables(self) -> list[str]:
        return [command[0] for command in self.commands]

    def __call__(self, command, *args, check=False, **kwargs):
        self.commands.append(command)
        if command[:2] == ["ssh", "-G"]:
            return subprocess.CompletedProcess(command, 0, self.ssh_g_stdout, "")
        if command[0] == self.failing_executable:
            if check:
                raise subprocess.CalledProcessError(
                    self.returncode, command, output="", stderr=self.stderr
                )
            return subprocess.CompletedProcess(command, self.returncode, "", "")
        return subprocess.CompletedProcess(command, 0, "", "")


@pytest.fixture(autouse=True)
def executables_on_path(monkeypatch: pytest.MonkeyPatch):
    # gh workflow runners may not have rsync/sshfs/fusermount: pretend they do.
    def patched_which(executable: str):
        return f"/usr/bin/{executable}"

    monkeypatch.setattr(shutil, "which", patched_which)


@pytest.fixture(autouse=True)
def reachable_host(monkeypatch: pytest.MonkeyPatch):
    # No network in tests: pretend every TCP connection works.
    class DummyConnection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def patched_create_connection(*args, **kwargs):
        return DummyConnection()

    monkeypatch.setattr(socket, "create_connection", patched_create_connection)


@pytest.fixture
def patched_subprocess_run(monkeypatch: pytest.MonkeyPatch):
    patched_run = PatchedSubprocessRun()
    monkeypatch.setattr(subprocess, "run", patched_run)
    return patched_run


@pytest.fixture
def web_base_path(tmp_path: Path):
    return tmp_path / "web/static"


@pytest.fixture
def sshfs_mount_path(tmp_path: Path):
    mount_path = tmp_path / "mnt/example_remote"
    mount_path.mkdir(parents=True)
    return mount_path


@pytest.fixture
def sshfs_config(sshfs_mount_path: Path):
    return {
        "remote_destination": "example_remote:path/to/site/",
        "sshfs_mount_path": sshfs_mount_path,
    }


@pytest.fixture
def publisher(
    sshfs_config: dict,
    web_base_path: Path,
    patched_subprocess_run: PatchedSubprocessRun,
):
    return SshfsRsyncPublisher(sshfs_config, web_base_path)


class Test__Registered:
    def test__sshfs_rsync_publisher_registered(self):
        # Assert
        assert publisher_registry.get("rsync_sshfs") is SshfsRsyncPublisher


class Test__InitPublisher:
    def test__init(self, publisher: SshfsRsyncPublisher, sshfs_mount_path: Path):
        # Assert
        assert publisher.sshfs_mount_path == sshfs_mount_path
        assert publisher.unmount_command == ["fusermount3", "-u"]

    def test__missing_mount_path_raises(self, web_base_path: Path):
        # Arrange
        config = {"remote_destination": "example_remote:path/to/site/"}

        # Act
        with pytest.raises(MissingKeysError):
            SshfsRsyncPublisher(config, web_base_path)

    def test__local_destination_raises(
        self, sshfs_config: dict, web_base_path: Path, tmp_path: Path
    ):
        # Arrange
        sshfs_config["remote_destination"] = str(tmp_path / "local")

        # Act
        with pytest.raises(ConfigError):
            SshfsRsyncPublisher(sshfs_config, web_base_path)

    def test__mount_path_not_a_directory_raises(
        self, sshfs_config: dict, web_base_path: Path, tmp_path: Path
    ):
        # Arrange
        sshfs_config["sshfs_mount_path"] = tmp_path / "no_such_dir"

        # Act
        with pytest.raises(FileNotFoundError):
            SshfsRsyncPublisher(sshfs_config, web_base_path)

    def test__mount_path_not_empty_raises(
        self, sshfs_config: dict, web_base_path: Path, sshfs_mount_path: Path
    ):
        # Arrange
        (sshfs_mount_path / "some_file.txt").write_text("not empty!")

        # Act
        with pytest.raises(ConfigError):
            SshfsRsyncPublisher(sshfs_config, web_base_path)

    def test__missing_sshfs_raises(
        self, sshfs_config: dict, web_base_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def patched_which_no_sshfs(executable: str):
            return None if executable == "sshfs" else f"/usr/bin/{executable}"

        monkeypatch.setattr(shutil, "which", patched_which_no_sshfs)

        # Act
        with pytest.raises(FileNotFoundError, match="sshfs"):
            SshfsRsyncPublisher(sshfs_config, web_base_path)


class Test__FindUnmountCommand:
    def test__fusermount_fallback(self, monkeypatch: pytest.MonkeyPatch):
        # Arrange
        def patched_which_fuse2_only(executable: str):
            return "/usr/bin/fusermount" if executable == "fusermount" else None

        monkeypatch.setattr(shutil, "which", patched_which_fuse2_only)

        # Act
        unmount_command = SshfsRsyncPublisher.find_unmount_command()

        # Assert
        assert unmount_command == ["fusermount", "-u"]

    def test__nothing_found_raises(self, monkeypatch: pytest.MonkeyPatch):
        # Arrange
        def patched_which_not_found(executable: str):
            return None

        monkeypatch.setattr(shutil, "which", patched_which_not_found)

        # Act
        with pytest.raises(FileNotFoundError):
            SshfsRsyncPublisher.find_unmount_command()


class Test__BuildCommands:
    def test__sshfs_command_defaults(
        self, publisher: SshfsRsyncPublisher, sshfs_mount_path: Path
    ):
        # Act
        command = publisher.build_sshfs_command()

        # Assert
        assert command[:3] == [
            "sshfs",
            "example_remote:path/to/site/",
            str(sshfs_mount_path),
        ]
        assert "BatchMode=yes" in command
        assert "reconnect" in command
        assert "-p" not in command  # Leave the port to the ssh config.

    def test__sshfs_command_with_key_and_port(
        self,
        sshfs_config: dict,
        web_base_path: Path,
        tmp_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        ssh_key_path = tmp_path / "test_key"
        ssh_key_path.write_text("not a real key")
        sshfs_config["ssh_key_path"] = ssh_key_path
        sshfs_config["ssh_port"] = 2222
        publisher = SshfsRsyncPublisher(sshfs_config, web_base_path)

        # Act
        command = publisher.build_sshfs_command()

        # Assert
        assert f"IdentityFile={ssh_key_path}" in command
        assert "IdentitiesOnly=yes" in command
        assert command[command.index("-p") + 1] == "2222"

    def test__rsync_command_targets_mount(
        self,
        publisher: SshfsRsyncPublisher,
        web_base_path: Path,
        sshfs_mount_path: Path,
    ):
        # Act
        command = publisher.build_rsync_command()

        # Assert
        assert "--rsh" not in command  # The mount is local.
        assert "--archive" not in command  # SFTP won't allow setting owner/group.
        assert {"--recursive", "--links", "--times"} <= set(command)
        assert command[-2:] == [f"{web_base_path}/", f"{sshfs_mount_path}/"]


class Test__VerifyConnection:
    def test__verify_mounts_and_unmounts(
        self,
        publisher: SshfsRsyncPublisher,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Assert - publisher fixture already ran verify_connection in __init__
        assert patched_subprocess_run.executables == ["ssh", "sshfs", "fusermount3"]

    def test__failed_mount_raises(
        self,
        sshfs_config: dict,
        web_base_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        failing_run = PatchedSubprocessRun(
            failing_executable="sshfs", stderr="Permission denied"
        )
        monkeypatch.setattr(subprocess, "run", failing_run)

        # Act
        with pytest.raises(PublisherConnectionError, match="Permission denied"):
            SshfsRsyncPublisher(sshfs_config, web_base_path)

    def test__unreachable_host_warns_not_raises(
        self,
        sshfs_config: dict,
        web_base_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        def cause_exception(*args, **kwargs):
            raise socket.timeout("timed out")

        monkeypatch.setattr(socket, "create_connection", cause_exception)

        # Act
        SshfsRsyncPublisher(sshfs_config, web_base_path)

        # Assert
        assert "sshfs" not in patched_subprocess_run.executables


class Test__Publish:
    def test__publish_mounts_rsyncs_unmounts(
        self,
        publisher: SshfsRsyncPublisher,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        patched_subprocess_run.commands.clear()  # Forget the verify_connection calls

        # Act
        published = publisher.publish()

        # Assert
        assert published
        assert patched_subprocess_run.executables == ["sshfs", "rsync", "fusermount3"]

    def test__leftover_mount_unmounted_first(
        self,
        publisher: SshfsRsyncPublisher,
        patched_subprocess_run: PatchedSubprocessRun,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        patched_subprocess_run.commands.clear()

        def patched_is_mount(self):
            return True

        monkeypatch.setattr(Path, "is_mount", patched_is_mount)

        # Act
        publisher.publish()

        # Assert
        assert patched_subprocess_run.executables == [
            "fusermount3",
            "sshfs",
            "rsync",
            "fusermount3",
        ]


class Test__PerformAllPublisherTasks:
    def test__returns_published_result(self, publisher: SshfsRsyncPublisher):
        # Act
        result = publisher.perform_all_publisher_tasks()

        # Assert
        assert isinstance(result, PublisherResult)
        assert result.name == "rsync_sshfs"
        assert result.success
        assert result.published

    def test__failed_rsync_still_unmounts(
        self, publisher: SshfsRsyncPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        failing_run = PatchedSubprocessRun(
            failing_executable="rsync", returncode=23, stderr="some files failed"
        )
        monkeypatch.setattr(subprocess, "run", failing_run)

        # Act
        result = publisher.perform_all_publisher_tasks()

        # Assert
        assert not result.success
        assert "some files failed" in result.detail
        assert failing_run.executables == ["sshfs", "rsync", "fusermount3"]

    def test__failed_mount_gives_failed_result(
        self, publisher: SshfsRsyncPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        failing_run = PatchedSubprocessRun(failing_executable="sshfs")
        monkeypatch.setattr(subprocess, "run", failing_run)

        # Act
        result = publisher.perform_all_publisher_tasks()

        # Assert
        assert not result.success
        assert "rsync" not in failing_run.executables  # Never rsync to an unmounted dir
        assert publisher.last_publish_time > 0.0  # Still backs off.
