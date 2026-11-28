import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from aas2rto.exc import ConfigError, MissingKeysError, UnexpectedKeysError
from aas2rto.web.publishers.registry import publisher_registry
from aas2rto.web.publishers.result import PublisherResult
from aas2rto.web.publishers.base_ssh_publisher import PublisherConnectionError
from aas2rto.web.publishers.rsync_publisher import RsyncPublisher

# subprocess.run is patched in test_aas2rto/conftest.py: no real rsync/ssh runs.


class PatchedSubprocessRun:
    """Replaces subprocess.run in these tests.

    Records every command it is given (in `self.commands`), and returns a canned
    result instead of running anything: fake `ssh -G` output, or a failure with
    `returncode` and `stderr` if asked for.
    """

    def __init__(self, returncode: int = 0, stderr: str = "", ssh_g_stdout: str = ""):
        self.commands: list[list[str]] = []
        self.returncode = returncode
        self.stderr = stderr
        self.ssh_g_stdout = ssh_g_stdout

    def __call__(self, command, *args, check=False, **kwargs):
        self.commands.append(command)
        if command[:2] == ["ssh", "-G"]:
            return subprocess.CompletedProcess(command, 0, self.ssh_g_stdout, "")
        if check and self.returncode != 0:
            raise subprocess.CalledProcessError(
                self.returncode, command, output="", stderr=self.stderr
            )
        return subprocess.CompletedProcess(command, self.returncode, "", self.stderr)


@pytest.fixture(autouse=True)
def rsync_on_path(monkeypatch: pytest.MonkeyPatch):
    # gh workflow runners may not have rsync: pretend it is there.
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
    patched_run = PatchedSubprocessRun(
        ssh_g_stdout="hostname io.example.com\nport 2222\n"
    )
    monkeypatch.setattr(subprocess, "run", patched_run)
    return patched_run


@pytest.fixture
def web_base_path(tmp_path: Path):
    return tmp_path / "web/static"


@pytest.fixture
def ssh_key_path(tmp_path: Path):
    key_path = tmp_path / "test_key"
    key_path.write_text("not a real key")
    return key_path


@pytest.fixture
def rsync_config():
    return {"remote_destination": "example_remote:path/to/site/"}


@pytest.fixture
def publisher(
    rsync_config: dict,
    web_base_path: Path,
    patched_subprocess_run: PatchedSubprocessRun,
):
    return RsyncPublisher(rsync_config, web_base_path)


class Test__Registered:
    def test__rsync_publisher_registered(self):
        # Assert
        assert publisher_registry.get("rsync") is RsyncPublisher


class Test__InitPublisher:
    def test__init(self, publisher: RsyncPublisher, web_base_path: Path):
        # Assert
        assert publisher.web_base_path == web_base_path
        assert publisher.remote_host == "example_remote"
        assert publisher.ssh_key_path is None
        assert publisher.ssh_config_path is None
        assert publisher.last_publish_time == 0.0

    def test__missing_remote_destination_raises(self, web_base_path: Path):
        # Act
        with pytest.raises(MissingKeysError):
            RsyncPublisher({}, web_base_path)

    def test__unexpected_key_raises(self, rsync_config: dict, web_base_path: Path):
        # Arrange
        rsync_config["ssh_command"] = "ssh -i key"  # Deliberately not supported

        # Act
        with pytest.raises(UnexpectedKeysError):
            RsyncPublisher(rsync_config, web_base_path)

    @pytest.mark.parametrize("destination", ["host::module", "rsync://host/module"])
    def test__daemon_destination_raises(self, destination: str, web_base_path: Path):
        # Act
        with pytest.raises(ConfigError):
            RsyncPublisher({"remote_destination": destination}, web_base_path)

    def test__missing_rsync_raises(
        self, rsync_config: dict, web_base_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def patched_which_not_found(executable: str):
            return None

        monkeypatch.setattr(shutil, "which", patched_which_not_found)

        # Act
        with pytest.raises(FileNotFoundError):
            RsyncPublisher(rsync_config, web_base_path)

    def test__missing_ssh_key_raises(
        self, rsync_config: dict, web_base_path: Path, tmp_path: Path
    ):
        # Arrange
        rsync_config["ssh_key_path"] = tmp_path / "no_such_key"

        # Act
        with pytest.raises(FileNotFoundError):
            RsyncPublisher(rsync_config, web_base_path)

    def test__key_and_ssh_config_warns(
        self,
        rsync_config: dict,
        web_base_path: Path,
        ssh_key_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
        caplog: pytest.LogCaptureFixture,
    ):
        # Arrange
        rsync_config["ssh_key_path"] = ssh_key_path
        rsync_config["ssh_config_path"] = ssh_key_path  # Any existing file will do

        # Act
        RsyncPublisher(rsync_config, web_base_path)

        # Assert
        assert "both ssh_key_path and ssh_config_path" in caplog.text


class Test__ParseRemoteHost:
    @pytest.mark.parametrize(
        "destination, expected_host",
        [
            ("example_remote:path/", "example_remote"),
            ("user@io.example.com:path/", "io.example.com"),
            ("io.example.com:", "io.example.com"),
            ("/local/path/", None),
            ("relative/dir:with_colon", None),  # ':' after '/': local, like rsync
        ],
    )
    def test__parse_remote_host(self, destination: str, expected_host: str):
        # Assert
        assert RsyncPublisher.parse_remote_host(destination) == expected_host


class Test__BuildCommands:
    def test__default_rsync_command(
        self, publisher: RsyncPublisher, web_base_path: Path
    ):
        # Act
        command = publisher.build_rsync_command()

        # Assert
        assert command[0] == "rsync"
        assert "--archive" in command
        assert "--timeout=60" in command
        assert "--delete" not in command
        assert "--partial" not in command
        assert command[-2] == f"{web_base_path}/"  # Trailing slash: copy contents.
        assert command[-1] == "example_remote:path/to/site/"

    def test__optional_flags(
        self,
        rsync_config: dict,
        web_base_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        rsync_config["delete_extraneous_files"] = True
        rsync_config["keep_partial_files"] = True
        publisher = RsyncPublisher(rsync_config, web_base_path)

        # Act
        command = publisher.build_rsync_command(dry_run=True)

        # Assert
        assert "--delete" in command
        assert "--partial" in command
        assert "--dry-run" in command

    def test__list_only_command(self, publisher: RsyncPublisher):
        # Act
        command = publisher.build_rsync_command(list_only=True)

        # Assert
        assert command[-2:] == ["--list-only", "example_remote:path/to/site/"]
        assert "--archive" not in command

    def test__ssh_command_defaults(self, publisher: RsyncPublisher):
        # Act
        ssh_command = publisher.build_ssh_command()

        # Assert
        assert "BatchMode=yes" in ssh_command  # Never wait for a password prompt.
        assert "ConnectTimeout=60" in ssh_command
        assert "-i" not in ssh_command.split()
        assert "-p" not in ssh_command.split()  # Leave the port to the ssh config.

    def test__ssh_command_with_key_port_and_config(
        self,
        rsync_config: dict,
        web_base_path: Path,
        ssh_key_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        rsync_config["ssh_key_path"] = ssh_key_path
        rsync_config["ssh_port"] = 2222
        rsync_config["ssh_config_path"] = ssh_key_path  # Any existing file will do
        publisher = RsyncPublisher(rsync_config, web_base_path)

        # Act
        ssh_command = publisher.build_ssh_command().split()

        # Assert
        assert ssh_command[ssh_command.index("-i") + 1] == str(ssh_key_path)
        assert "IdentitiesOnly=yes" in ssh_command
        assert ssh_command[ssh_command.index("-p") + 1] == "2222"
        assert ssh_command[ssh_command.index("-F") + 1] == str(ssh_key_path)

    def test__key_path_with_space_is_quoted(
        self,
        rsync_config: dict,
        web_base_path: Path,
        tmp_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        key_path = tmp_path / "my keys" / "key"
        key_path.parent.mkdir()
        key_path.write_text("not a real key")
        rsync_config["ssh_key_path"] = key_path
        publisher = RsyncPublisher(rsync_config, web_base_path)

        # Act
        ssh_command = publisher.build_ssh_command()

        # Assert
        assert f"'{key_path}'" in ssh_command

    def test__local_destination_has_no_rsh(
        self,
        web_base_path: Path,
        tmp_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        publisher = RsyncPublisher(
            {"remote_destination": str(tmp_path / "dest")}, web_base_path
        )

        # Act
        command = publisher.build_rsync_command()

        # Assert
        assert publisher.build_ssh_command() is None
        assert "--rsh" not in command


class Test__VerifyConnection:
    def test__verify_runs_ssh_g_then_list_only(
        self, publisher: RsyncPublisher, patched_subprocess_run: PatchedSubprocessRun
    ):
        # Assert - publisher fixture already ran verify_connection in __init__
        assert patched_subprocess_run.commands[0][:2] == ["ssh", "-G"]
        assert "--list-only" in patched_subprocess_run.commands[1]

    def test__resolve_ssh_target(self, publisher: RsyncPublisher):
        # Act
        hostname, port = publisher.resolve_ssh_target()

        # Assert - from PatchedSubprocessRun's fake `ssh -G` output
        assert hostname == "io.example.com"
        assert port == 2222

    def test__unreachable_host_warns_not_raises(
        self,
        rsync_config: dict,
        web_base_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        def cause_exception(*args, **kwargs):
            raise socket.timeout("timed out")

        monkeypatch.setattr(socket, "create_connection", cause_exception)

        # Act
        publisher = RsyncPublisher(rsync_config, web_base_path)

        # Assert
        assert publisher.verify_connection() is False
        assert not any("--list-only" in c for c in patched_subprocess_run.commands)

    def test__failed_listing_raises(
        self,
        rsync_config: dict,
        web_base_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        failing_run = PatchedSubprocessRun(returncode=255, stderr="Permission denied")
        monkeypatch.setattr(subprocess, "run", failing_run)

        # Act
        with pytest.raises(PublisherConnectionError, match="Permission denied"):
            RsyncPublisher(rsync_config, web_base_path)

    def test__verify_connection_false_skips(
        self,
        rsync_config: dict,
        web_base_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        rsync_config["verify_connection"] = False

        # Act
        RsyncPublisher(rsync_config, web_base_path)

        # Assert
        assert patched_subprocess_run.commands == []


class Test__Publish:
    def test__publish(
        self, publisher: RsyncPublisher, patched_subprocess_run: PatchedSubprocessRun
    ):
        # Act
        published = publisher.publish()

        # Assert
        assert published
        assert "--archive" in patched_subprocess_run.commands[-1]
        assert publisher.last_publish_time > 0.0

    def test__no_publish_within_interval(self, publisher: RsyncPublisher):
        # Arrange
        publisher.publish()

        # Act
        published = publisher.publish()

        # Assert
        assert not published

    def test__failed_publish_raises_and_backs_off(
        self, publisher: RsyncPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        monkeypatch.setattr(subprocess, "run", PatchedSubprocessRun(returncode=23))

        # Act
        with pytest.raises(subprocess.CalledProcessError):
            publisher.publish()

        # Assert
        assert publisher.last_publish_time > 0.0  # Wait publish_interval.


class Test__PerformAllPublisherTasks:
    def test__returns_published_result(self, publisher: RsyncPublisher):
        # Act
        result = publisher.perform_all_publisher_tasks()

        # Assert
        assert isinstance(result, PublisherResult)
        assert result.name == "rsync"
        assert result.success
        assert result.published

    def test__second_call_skipped(self, publisher: RsyncPublisher):
        # Arrange
        publisher.perform_all_publisher_tasks()

        # Act
        result = publisher.perform_all_publisher_tasks()

        # Assert
        assert result.success
        assert not result.published
        assert result.detail.startswith("skip")

    def test__failed_rsync_gives_failed_result(
        self, publisher: RsyncPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        failing_run = PatchedSubprocessRun(returncode=23, stderr="some files failed")
        monkeypatch.setattr(subprocess, "run", failing_run)

        # Act
        result = publisher.perform_all_publisher_tasks()

        # Assert
        assert not result.success
        assert not result.published
        assert isinstance(result.exc, subprocess.CalledProcessError)
        assert "some files failed" in result.detail
