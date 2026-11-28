import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from aas2rto.exc import ConfigError, MissingKeysError, UnexpectedKeysError
from aas2rto.web.publishers.base_ssh_publisher import PublisherConnectionError
from aas2rto.web.publishers.registry import publisher_registry
from aas2rto.web.publishers.result import PublisherResult
from aas2rto.web.publishers.sftp_publisher import SftpPublisher

# subprocess.run is patched in test_aas2rto/conftest.py: no real lftp/ssh runs.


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
            return subprocess.CompletedProcess(
                command, self.returncode, "", self.stderr
            )
        return subprocess.CompletedProcess(command, 0, "", "")


@pytest.fixture(autouse=True)
def lftp_on_path(monkeypatch: pytest.MonkeyPatch):
    # gh workflow runners may not have lftp: pretend it is there.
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
def sftp_config():
    return {"remote_destination": "example_remote:path/to/site/"}


@pytest.fixture
def publisher(
    sftp_config: dict,
    web_base_path: Path,
    patched_subprocess_run: PatchedSubprocessRun,
):
    return SftpPublisher(sftp_config, web_base_path)


def get_lftp_script(lftp_command: list[str]) -> str:
    assert lftp_command[:2] == ["lftp", "-c"]
    return lftp_command[2]


class Test__Registered:
    def test__sftp_publisher_registered(self):
        # Assert
        assert publisher_registry.get("sftp") is SftpPublisher


class Test__InitPublisher:
    def test__init(self, publisher: SftpPublisher):
        # Assert
        assert publisher.remote_host == "example_remote"
        assert publisher.remote_path == "path/to/site/"
        assert publisher.remote_user is None

    def test__user_parsed(
        self,
        sftp_config: dict,
        web_base_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        sftp_config["remote_destination"] = "someone@example_remote:path/"

        # Act
        publisher = SftpPublisher(sftp_config, web_base_path)

        # Assert
        assert publisher.remote_user == "someone"
        assert publisher.remote_host == "example_remote"

    def test__missing_remote_destination_raises(self, web_base_path: Path):
        # Act
        with pytest.raises(MissingKeysError):
            SftpPublisher({}, web_base_path)

    def test__unexpected_key_raises(self, sftp_config: dict, web_base_path: Path):
        # Arrange
        sftp_config["keep_partial_files"] = True  # rsync only!

        # Act
        with pytest.raises(UnexpectedKeysError):
            SftpPublisher(sftp_config, web_base_path)

    def test__local_destination_raises(
        self, sftp_config: dict, web_base_path: Path, tmp_path: Path
    ):
        # Arrange
        sftp_config["remote_destination"] = str(tmp_path / "local")

        # Act
        with pytest.raises(ConfigError):
            SftpPublisher(sftp_config, web_base_path)

    def test__missing_lftp_raises(
        self, sftp_config: dict, web_base_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def patched_which_not_found(executable: str):
            return None

        monkeypatch.setattr(shutil, "which", patched_which_not_found)

        # Act
        with pytest.raises(FileNotFoundError, match="lftp"):
            SftpPublisher(sftp_config, web_base_path)


class Test__QuoteForLftp:
    @pytest.mark.parametrize(
        "value, expected",
        [
            ("plain/path", '"plain/path"'),
            ("with space/", '"with space/"'),
            ('with"quote', '"with\\"quote"'),
            ("with\\backslash", '"with\\\\backslash"'),
        ],
    )
    def test__quote_for_lftp(self, value: str, expected: str):
        # Assert
        assert SftpPublisher.quote_for_lftp(value) == expected


class Test__BuildCommands:
    def test__lftp_settings(self, publisher: SftpPublisher):
        # Act
        settings = publisher.build_lftp_settings()

        # Assert
        assert "set cmd:fail-exit yes" in settings
        assert "set net:max-retries 2" in settings  # Don't retry ~forever
        assert "set net:timeout 60" in settings
        assert settings[-1] == "open sftp://example_remote"  # No user in the URL

    def test__connect_program_has_ssh_options(self, publisher: SftpPublisher):
        # Act
        connect_program = publisher.build_connect_program()

        # Assert
        assert connect_program.startswith("ssh ")
        assert "BatchMode=yes" in connect_program
        assert "-l" not in connect_program.split()  # No user given

    def test__connect_program_has_user(
        self,
        sftp_config: dict,
        web_base_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        sftp_config["remote_destination"] = "someone@example_remote:path/"
        publisher = SftpPublisher(sftp_config, web_base_path)

        # Act
        connect_program = publisher.build_connect_program().split()

        # Assert
        assert connect_program[connect_program.index("-l") + 1] == "someone"

    def test__connect_program_with_key_and_port(
        self,
        sftp_config: dict,
        web_base_path: Path,
        tmp_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        ssh_key_path = tmp_path / "test_key"
        ssh_key_path.write_text("not a real key")
        sftp_config["ssh_key_path"] = ssh_key_path
        sftp_config["ssh_port"] = 2222
        publisher = SftpPublisher(sftp_config, web_base_path)

        # Act
        connect_program = publisher.build_connect_program().split()

        # Assert
        assert connect_program[connect_program.index("-i") + 1] == str(ssh_key_path)
        assert connect_program[connect_program.index("-p") + 1] == "2222"

    def test__default_mirror_command(
        self, publisher: SftpPublisher, web_base_path: Path
    ):
        # Act
        mirror_command = publisher.build_mirror_command()

        # Assert
        assert mirror_command.startswith("mirror --reverse --only-newer --no-perms")
        assert "--delete" not in mirror_command
        assert mirror_command.endswith(f'"{web_base_path}/" "path/to/site/"')

    def test__mirror_optional_flags(
        self,
        sftp_config: dict,
        web_base_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        sftp_config["delete_extraneous_files"] = True
        publisher = SftpPublisher(sftp_config, web_base_path)

        # Act
        mirror_command = publisher.build_mirror_command(dry_run=True)

        # Assert
        assert "--delete" in mirror_command
        assert "--dry-run" in mirror_command

    def test__empty_remote_path_is_home(
        self,
        sftp_config: dict,
        web_base_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
    ):
        # Arrange
        sftp_config["remote_destination"] = "example_remote:"
        publisher = SftpPublisher(sftp_config, web_base_path)

        # Act
        mirror_command = publisher.build_mirror_command()

        # Assert
        assert mirror_command.endswith('"."')

    def test__lftp_command_is_one_script(self, publisher: SftpPublisher):
        # Act
        lftp_command = publisher.build_lftp_command(["cd somewhere"])

        # Assert
        assert len(lftp_command) == 3  # lftp, -c, script: no shell involved
        assert get_lftp_script(lftp_command).endswith("; cd somewhere")


class Test__VerifyConnection:
    def test__verify_runs_ssh_g_then_lftp_cd(
        self, publisher: SftpPublisher, patched_subprocess_run: PatchedSubprocessRun
    ):
        # Assert - publisher fixture already ran verify_connection in __init__
        assert patched_subprocess_run.executables == ["ssh", "lftp"]
        lftp_script = get_lftp_script(patched_subprocess_run.commands[1])
        assert lftp_script.endswith('; cd "path/to/site/"')

    def test__failed_cd_raises(
        self,
        sftp_config: dict,
        web_base_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        failing_run = PatchedSubprocessRun(
            failing_executable="lftp", stderr="Login failed"
        )
        monkeypatch.setattr(subprocess, "run", failing_run)

        # Act
        with pytest.raises(PublisherConnectionError, match="Login failed"):
            SftpPublisher(sftp_config, web_base_path)

    def test__unreachable_host_warns_not_raises(
        self,
        sftp_config: dict,
        web_base_path: Path,
        patched_subprocess_run: PatchedSubprocessRun,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        def cause_exception(*args, **kwargs):
            raise socket.timeout("timed out")

        monkeypatch.setattr(socket, "create_connection", cause_exception)

        # Act
        SftpPublisher(sftp_config, web_base_path)

        # Assert
        assert "lftp" not in patched_subprocess_run.executables


class Test__Publish:
    def test__publish_runs_mirror(
        self, publisher: SftpPublisher, patched_subprocess_run: PatchedSubprocessRun
    ):
        # Arrange
        patched_subprocess_run.commands.clear()  # Forget the verify_connection calls

        # Act
        published = publisher.publish()

        # Assert
        assert published
        lftp_script = get_lftp_script(patched_subprocess_run.commands[-1])
        assert "; mirror --reverse" in lftp_script

    def test__no_publish_within_interval(self, publisher: SftpPublisher):
        # Arrange
        publisher.publish()

        # Act
        published = publisher.publish()

        # Assert
        assert not published


class Test__PerformAllPublisherTasks:
    def test__returns_published_result(self, publisher: SftpPublisher):
        # Act
        result = publisher.perform_all_publisher_tasks()

        # Assert
        assert isinstance(result, PublisherResult)
        assert result.name == "sftp"
        assert result.success
        assert result.published

    def test__failed_mirror_gives_failed_result(
        self, publisher: SftpPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        failing_run = PatchedSubprocessRun(
            failing_executable="lftp", stderr="put: Access failed"
        )
        monkeypatch.setattr(subprocess, "run", failing_run)

        # Act
        result = publisher.perform_all_publisher_tasks()

        # Assert
        assert not result.success
        assert "Access failed" in result.detail
        assert publisher.last_publish_time > 0.0  # Still backs off.
