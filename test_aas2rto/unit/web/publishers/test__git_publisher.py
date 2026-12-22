import pytest
import subprocess
from pathlib import Path

from aas2rto.exc import MissingKeysError, UnexpectedKeysError
from aas2rto.web.publishers.git_publisher import GitPublisher
from aas2rto.web.publishers.registry import publisher_registry
from aas2rto.web.publishers.result import PublisherResult


@pytest.fixture
def git_config(tmp_path: Path):

    deploy_key_path = tmp_path / "test_deploy_key"
    deploy_key_path.touch()
    return {
        "user_email": "user@example.com",
        "remote_url": "git@github.com/example/example",
        "remote_name": "origin",
        "branch": "some_branch",
        "deploy_key_path": deploy_key_path,
    }


@pytest.fixture
def local_git_config(tmp_path: Path):
    # No remote params, and a deploy key that does NOT exist.
    return {
        "user_email": "user@example.com",
        "branch": "some_branch",
        "deploy_key_path": tmp_path / "missing_deploy_key",
        "use_remote": False,
    }


@pytest.fixture
def web_base_path(tmp_path: Path):
    p = tmp_path / "static"
    p.mkdir()
    return p


@pytest.fixture
def patched_publisher(git_config: dict, web_base_path: Path):
    # Remember os.check_output() is patched in top-level conftest.py,
    # so no actual git-commands are run.
    return GitPublisher(git_config, web_base_path)


@pytest.fixture
def captured_commands(monkeypatch: pytest.MonkeyPatch):
    # Record the commands passed to check_output (still run nothing).
    commands = []

    def capture_check_output(command, *args, **kwargs):
        commands.append(command)
        return "".encode()

    monkeypatch.setattr(subprocess, "check_output", capture_check_output)
    return commands


class Test__PatchedGitCommands:
    def test__git_add(self, patched_publisher: GitPublisher):
        # Act
        output = patched_publisher._git_add_all()

        # Assert
        assert output == ""

    def test__git_commit(self, patched_publisher: GitPublisher):
        # Act
        output = patched_publisher._git_commit()

        # Assert
        assert output == ""

    def test__git_push(self, patched_publisher: GitPublisher):
        # Act
        output = patched_publisher._git_push()

        # Assert
        assert output == ""

    def test__git_add_command(
        self,
        patched_publisher: GitPublisher,
        web_base_path: Path,
        captured_commands: list,
    ):
        # Act
        patched_publisher._git_add_all()

        # Assert
        expected_command = ["git", "-C", str(web_base_path), "add", "--all"]
        assert captured_commands[-1] == expected_command

    def test__git_commit_command(
        self,
        patched_publisher: GitPublisher,
        web_base_path: Path,
        captured_commands: list,
    ):
        # Act
        patched_publisher._git_commit()

        # Assert
        command = captured_commands[-1]
        assert command[:5] == ["git", "-C", str(web_base_path), "commit", "-m"]
        assert command[5].startswith("Update ")  # One argument, despite the space
        assert command[-1] == "--allow-empty"

    def test__git_push_command(
        self,
        patched_publisher: GitPublisher,
        web_base_path: Path,
        captured_commands: list,
    ):
        # Act
        patched_publisher._git_push()

        # Assert
        assert captured_commands[-1] == [
            "git",
            "-C",
            str(web_base_path),
            "push",
            "--set-upstream",
            "origin",
            "some_branch",
            "--force",
        ]

    def test__git_push_uses_deploy_key(
        self, patched_publisher: GitPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        captured_kwargs = {}

        def capture_check_output(*args, **kwargs):
            captured_kwargs.update(kwargs)
            return "".encode()

        monkeypatch.setattr(subprocess, "check_output", capture_check_output)
        deploy_key_path = patched_publisher.config["deploy_key_path"]

        # Act
        patched_publisher._git_push()

        # Assert
        git_ssh_command = captured_kwargs["env"]["GIT_SSH_COMMAND"]
        assert f"-i {deploy_key_path}" in git_ssh_command
        assert captured_kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"


class Test__InitPublisher:

    def test__missing_branch_adds_key(self, git_config: dict, web_base_path: Path):
        # Arrange
        git_config.pop("branch")

        # Act
        gp = GitPublisher(git_config, web_base_path)

        # Assert
        assert gp.config["branch"] == "main"  # Added to config

    def test__deploy_key_path_str_becomes_path(
        self, git_config: dict, web_base_path: Path
    ):
        # Arrange
        key_path = git_config["deploy_key_path"]
        git_config["deploy_key_path"] = str(key_path)

        # Act
        gp = GitPublisher(git_config, web_base_path)

        # Assert
        assert gp.config["deploy_key_path"] == key_path

    def test__missing_deploy_key_raises(self, git_config: dict, web_base_path: Path):
        # Arrange
        key_path = git_config["deploy_key_path"]
        key_path.unlink()

        # Act
        with pytest.raises(FileNotFoundError):
            gp = GitPublisher(git_config, web_base_path)

    def test__unexpected_git_key_raises(self, git_config: dict, web_base_path: Path):
        # Arrange
        git_config["aaagh"] = "some text here"

        # Act
        with pytest.raises(UnexpectedKeysError):
            p = GitPublisher(git_config, web_base_path)

    def test__failed_clone_gives_new_repo(
        self,
        git_config: dict,
        web_base_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        def cause_exception(*args, **kwargs):
            raise subprocess.CalledProcessError(404, "clone")

        monkeypatch.setattr(GitPublisher, "clone_existing_repo", cause_exception)

        # Act
        publisher = GitPublisher(git_config, web_base_path)

        # Assert
        assert publisher.git_repo_status == "new_init"

    def test__successful_clone(
        self,
        git_config: dict,
        web_base_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        def clone_creates_git_dir(command, *args, **kwargs):
            if "clone" in command:
                (web_base_path / ".git").mkdir()  # As a real clone would
            return "".encode()

        monkeypatch.setattr(subprocess, "check_output", clone_creates_git_dir)

        # Act
        publisher = GitPublisher(git_config, web_base_path)

        # Assert
        assert publisher.git_repo_status == "cloned"

    def test__use_existing_repo(self, git_config: dict, web_base_path: Path):
        # Arrange
        git_dir = web_base_path / ".git"
        git_dir.mkdir(exist_ok=True, parents=True)

        # Act
        publisher = GitPublisher(git_config, web_base_path)

        # Assert
        assert publisher.git_repo_status == "existing"

    @pytest.mark.parametrize("repo_status", ["new_init", "cloned", "existing"])
    def test__user_email_set_for_all_repos(
        self,
        git_config: dict,
        web_base_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        repo_status: str,
    ):
        # Arrange
        commands = []
        if repo_status == "existing":
            (web_base_path / ".git").mkdir()

        def fake_check_output(command, *args, **kwargs):
            commands.append(command)
            if "clone" in command:
                if repo_status == "new_init":
                    raise subprocess.CalledProcessError(128, command)
                (web_base_path / ".git").mkdir()  # As a real clone would
            return "".encode()

        monkeypatch.setattr(subprocess, "check_output", fake_check_output)

        # Act
        publisher = GitPublisher(git_config, web_base_path)

        # Assert
        assert publisher.git_repo_status == repo_status
        email_command = ["git", "-C", str(web_base_path)]
        email_command += ["config", "user.email", "user@example.com"]
        assert commands.count(email_command) == 1

    def test__bad_config_key_raises(self, git_config: dict, web_base_path: Path):
        # Arrange
        git_config["blah"] = 100.0

        # Act
        with pytest.raises(UnexpectedKeysError):
            publisher = GitPublisher(git_config, web_base_path)

    def test__missing_config_key_raises(self, git_config: dict, web_base_path: Path):
        # Arrange
        git_config.pop("user_email")

        # Act
        with pytest.raises(MissingKeysError):
            publisher = GitPublisher(git_config, web_base_path)


class Test__CheckRemoteAccess:
    def test__no_write_access_raises(
        self, git_config: dict, web_base_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        commands = []

        def refuse_push(command, *args, **kwargs):
            commands.append(command)
            if "push" in command:
                raise subprocess.CalledProcessError(128, command, b"read only key")
            return "".encode()

        monkeypatch.setattr(subprocess, "check_output", refuse_push)

        # Act
        with pytest.raises(PermissionError, match="read only key"):
            GitPublisher(git_config, web_base_path)

        # Assert
        assert "--dry-run" in commands[-1]  # Stopped before clone/init

    def test__not_checked_if_local(
        self, local_git_config: dict, web_base_path: Path, captured_commands: list
    ):
        # Act
        GitPublisher(local_git_config, web_base_path)

        # Assert
        assert not any("push" in command for command in captured_commands)


class Test__Publish:
    def test__publish(self, patched_publisher: GitPublisher):
        # Act
        has_published = patched_publisher.publish()

        # Assert
        assert has_published

    def test__publish_wait_for_interval(self, patched_publisher: GitPublisher):
        # Arrange
        publish_first = patched_publisher.publish()
        assert publish_first

        # Act
        publish_second = patched_publisher.publish()
        assert not publish_second


class Test__Registered:
    def test__git_publisher_registered(self):
        # Assert
        assert publisher_registry.get("git") is GitPublisher


class Test__PerformAllPublisherTasks:
    def test__returns_published_result(self, patched_publisher: GitPublisher):
        # Act
        result = patched_publisher.perform_all_publisher_tasks()

        # Assert
        assert isinstance(result, PublisherResult)
        assert result.name == "git"
        assert result.success
        assert result.published

    def test__second_call_skipped(self, patched_publisher: GitPublisher):
        # Arrange
        patched_publisher.perform_all_publisher_tasks()

        # Act
        result = patched_publisher.perform_all_publisher_tasks()

        # Assert
        assert result.success  # A skip is not a failure...
        assert not result.published  # ...but nothing was pushed.
        assert result.detail.startswith("skip")

    def test__failed_command_gives_failed_result(
        self, patched_publisher: GitPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def cause_exception(*args, **kwargs):
            raise subprocess.CalledProcessError(128, "git push")

        monkeypatch.setattr(subprocess, "check_output", cause_exception)

        # Act
        result = patched_publisher.perform_all_publisher_tasks()

        # Assert
        assert not result.success
        assert not result.published
        assert isinstance(result.exc, subprocess.CalledProcessError)

    def test__failure_backs_off(
        self, patched_publisher: GitPublisher, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def cause_exception(*args, **kwargs):
            raise subprocess.CalledProcessError(128, "git push")

        monkeypatch.setattr(subprocess, "check_output", cause_exception)
        assert patched_publisher.last_publish_time == 0.0

        # Act
        patched_publisher.perform_all_publisher_tasks()

        # Assert
        assert patched_publisher.last_publish_time > 0.0  # Wait publish_interval.


class Test__UseRemoteDefault:
    def test__use_remote_true_by_default(self, patched_publisher: GitPublisher):
        # Assert
        assert patched_publisher.use_remote is True

    @pytest.mark.parametrize(
        "remote_key", ["remote_url", "remote_name", "deploy_key_path"]
    )
    def test__missing_remote_key_raises_by_default(
        self, git_config: dict, web_base_path: Path, remote_key: str
    ):
        # Arrange
        git_config.pop(remote_key)

        # Act
        with pytest.raises(MissingKeysError):
            GitPublisher(git_config, web_base_path)


class Test__LocalOnly:
    def test__init_without_remote_params(
        self, local_git_config: dict, web_base_path: Path
    ):
        # Act
        publisher = GitPublisher(local_git_config, web_base_path)

        # Assert
        assert publisher.use_remote is False
        assert publisher.config["remote_url"] is None
        assert publisher.config["remote_name"] is None

    def test__init_without_deploy_key_path(
        self, local_git_config: dict, web_base_path: Path
    ):
        # Arrange
        local_git_config.pop("deploy_key_path")

        # Act
        publisher = GitPublisher(local_git_config, web_base_path)

        # Assert
        assert publisher.config["deploy_key_path"] is None

    def test__missing_deploy_key_allowed(
        self, local_git_config: dict, web_base_path: Path
    ):
        # Arrange
        assert not local_git_config["deploy_key_path"].exists()

        # Act
        GitPublisher(local_git_config, web_base_path)  # No FileNotFoundError

    def test__missing_user_email_raises(
        self, local_git_config: dict, web_base_path: Path
    ):
        # Arrange
        local_git_config.pop("user_email")

        # Act
        with pytest.raises(MissingKeysError):
            GitPublisher(local_git_config, web_base_path)

    def test__remote_params_still_accepted(
        self, local_git_config: dict, web_base_path: Path
    ):
        # Arrange - eg. temporarily switching off pushing, without editing the rest.
        local_git_config["remote_url"] = "git@github.com/example/example"
        local_git_config["remote_name"] = "origin"

        # Act
        GitPublisher(local_git_config, web_base_path)  # No UnexpectedKeysError

    def test__no_clone_or_remote_on_init(
        self,
        local_git_config: dict,
        web_base_path: Path,
        captured_commands: list,
    ):
        # Act
        publisher = GitPublisher(local_git_config, web_base_path)

        # Assert
        assert publisher.git_repo_status == "new_init"
        subcommands = [command[3] for command in captured_commands]
        assert "init" in subcommands
        assert "clone" not in [command[1] for command in captured_commands]
        assert "remote" not in subcommands

    def test__existing_repo_no_remote_check(
        self,
        local_git_config: dict,
        web_base_path: Path,
        captured_commands: list,
    ):
        # Arrange
        (web_base_path / ".git").mkdir()

        # Act
        publisher = GitPublisher(local_git_config, web_base_path)

        # Assert
        assert publisher.git_repo_status == "existing"
        subcommands = [command[3] for command in captured_commands]
        assert subcommands == ["config"]  # Only sets user.email

    def test__publish_commits_without_push(
        self,
        local_git_config: dict,
        web_base_path: Path,
        captured_commands: list,
    ):
        # Arrange
        publisher = GitPublisher(local_git_config, web_base_path)
        captured_commands.clear()  # Only look at publish() commands

        # Act
        has_published = publisher.publish()

        # Assert
        assert has_published
        subcommands = [command[3] for command in captured_commands]
        assert subcommands == ["add", "commit"]

    def test__perform_tasks_published_means_committed(
        self, local_git_config: dict, web_base_path: Path
    ):
        # Arrange
        publisher = GitPublisher(local_git_config, web_base_path)

        # Act
        result = publisher.perform_all_publisher_tasks()

        # Assert
        assert result.success
        assert result.published  # Committed, not pushed.
        assert "use_remote=False" in result.detail

    def test__local_publish_waits_for_interval(
        self, local_git_config: dict, web_base_path: Path
    ):
        # Arrange
        publisher = GitPublisher(local_git_config, web_base_path)
        publisher.perform_all_publisher_tasks()

        # Act
        result = publisher.perform_all_publisher_tasks()

        # Assert
        assert result.success
        assert not result.published
        assert result.detail.startswith("skip")
