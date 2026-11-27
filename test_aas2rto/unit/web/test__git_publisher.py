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
def web_base_path(tmp_path: Path):
    p = tmp_path / "static"
    p.mkdir()
    return p


@pytest.fixture
def patched_publisher(git_config: dict, web_base_path: Path):
    # Remember os.check_output() is patched in top-level conftest.py,
    # so no actual git-commands are run.
    return GitPublisher(git_config, web_base_path)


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

    def test__use_existing_repo(self, git_config: dict, web_base_path: Path):
        # Arrange
        git_dir = web_base_path / ".git"
        git_dir.mkdir(exist_ok=True, parents=True)

        # Act
        publisher = GitPublisher(git_config, web_base_path)

        # Assert
        assert publisher.git_repo_status == "existing"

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
