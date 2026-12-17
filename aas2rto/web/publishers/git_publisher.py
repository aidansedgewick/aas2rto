from __future__ import annotations

import copy
import os
import shlex
import subprocess
import tempfile
import time
from logging import getLogger
from pathlib import Path

from astropy.time import Time

from aas2rto.utils.config import check_unexpected_config_keys, check_missing_config_keys
from aas2rto.web.publishers.base import BasePublisher
from aas2rto.web.publishers.registry import publisher_registry
from aas2rto.web.publishers.result import PublisherResult

logger = getLogger("git_publisher")


@publisher_registry.register()
class GitPublisher(BasePublisher):

    name = "git"

    default_deploy_key_path = "~/.ssh/aas2rto_deploy_key"

    default_config = {
        "publish_interval": 1800.0,
        "branch": "main",
        "deploy_key_path": default_deploy_key_path,
        "use_remote": True,
    }
    required_config_parameters = (
        "user_email",  # Still required with use_remote: False - commits need it.
        "remote_url",
        "remote_name",
    )
    remote_config_parameters = ("remote_url", "remote_name")  # Not needed if local.
    expected_config_parameters = (*required_config_parameters, *default_config.keys())
    config_comments = {
        "user_email": "Email for the commits",
        "remote_url": "Repo to push to, eg. 'git@github.com:<user>/<repo>.git'",
        "remote_name": "Name for the remote, eg. 'origin'",
        "publish_interval": "Min time between publishes (commits) [s]",
        "branch": "Branch to commit on, and force-push to (its history is replaced)",
        "deploy_key_path": "Private key with write access to the repo",
        "use_remote": "Push to remote. If False: commit only, remote params not needed",
    }

    def __init__(self, config: dict, web_base_path: Path):

        self.config = copy.deepcopy(self.default_config)
        self.config.update(config)
        self.use_remote = self.config["use_remote"]

        # Some checks on deploy key
        deploy_key_path = self.config.get("deploy_key_path", None)
        if deploy_key_path is None:
            deploy_key_path = self.default_deploy_key_path
        self.config["deploy_key_path"] = Path(deploy_key_path).expanduser()
        if self.use_remote and not self.config["deploy_key_path"].exists():
            msg = (
                f"No deploy key found at {deploy_key_path}.\n"
                f"Generate one (no passphrase) with:\n"
                f"  \033[35;1mssh-keygen -t ed25519 -f {deploy_key_path} -N ''\033[0m\n"
                f"then add {deploy_key_path}.pub as a Deploy Key (with write access) "
                f"on your GitHub repo's Settings -> Deploy keys."
            )
            raise FileNotFoundError(msg)

        check_unexpected_config_keys(
            self.config,
            self.expected_config_parameters,
            name="web.static_pages.publishers.git",
            raise_exc=True,
        )
        required_config_parameters = self.required_config_parameters
        if not self.use_remote:
            required_config_parameters = tuple(
                key
                for key in required_config_parameters
                if key not in self.remote_config_parameters
            )
        check_missing_config_keys(
            self.config,
            required_config_parameters,
            name="web.static_pages.publishers.git",
            raise_exc=True,
        )

        self.web_base_path = web_base_path
        self.git_repo_status = None  # Mainly for testing
        self.last_publish_time = 0.0
        self.prepare_git_repo()

    def prepare_git_repo(self):

        git_branch = self.config["branch"]

        if self.use_remote:
            self.check_remote_access()  # Before clone: a failed clone inits a new repo

        git_dir = self.web_base_path / ".git"
        if not git_dir.exists() and not self.use_remote:
            logger.info("use_remote=False: no clone, initialise local repo")
            self.init_new_git_repo()
        elif not git_dir.exists():
            try:
                logger.info("first try to clone an existing repo (at depth=1)...")
                self.clone_existing_repo()
            except subprocess.CalledProcessError as e:
                logger.error("no existing repo available")
                self.init_new_git_repo()
        else:
            logger.info("'.git' already initialised - use existing")
            self.git_repo_status = "existing"  # 'cloned' or 'new_init' set above...

        self._git_set_user_email()  # New, cloned and existing repos all need it.

        if not self.use_remote:
            return

        # Check if remote is known - if not add remote
        git_remote_cmd = f"git -C {self.web_base_path} remote -v"
        cmd = shlex.split(git_remote_cmd)
        remote_output = subprocess.check_output(cmd).decode("utf-8")
        if not remote_output:
            self._git_add_remote()

        # git_branch_command = f"git -C {self.web_base_path} -M {git_branch}"

    def _get_remote_env(self) -> dict:
        deploy_key_path = shlex.quote(str(self.config["deploy_key_path"]))

        env = os.environ.copy()
        # IdentitiesOnly: only try the deploy key, not other keys from ssh-agent.
        # BatchMode: fail instead of prompting (passphrase, unknown host).
        # ConnectTimeout: give up on an unreachable host after 15s.
        env["GIT_SSH_COMMAND"] = (
            f"ssh -i {deploy_key_path} -o IdentitiesOnly=yes "
            "-o BatchMode=yes -o ConnectTimeout=15"
        )
        env["GIT_TERMINAL_PROMPT"] = "0"  # Same for https: fail, don't prompt.
        return env

    def check_remote_access(self):
        """Raise PermissionError if we can't push to remote_url. Changes nothing there.

        A dry-run push, as reading (eg. 'git ls-remote') also works with a
        read-only deploy key. Pushes an empty tree from a temporary repo, so that
        it works before there are any commits."""
        remote_url = self.config["remote_url"]

        logger.info(f"check write access to {remote_url}")
        with tempfile.TemporaryDirectory() as temp_dir:
            git = ["git", "-C", temp_dir]

            # Not checks, only setup: push needs a local repo, and an object to push.
            # An empty tree is the simplest object: no files, commits or user.email.
            subprocess.check_output([*git, "init", "--bare"])
            tree_cmd = [*git, "hash-object", "-t", "tree", "-w", "--stdin"]
            tree = subprocess.check_output(tree_cmd, stdin=subprocess.DEVNULL)

            # The check. Even with --dry-run, git connects to the remote and asks to
            # write (git-receive-pack), so this fails if:
            #   - the host can't be reached, or is not in known_hosts
            #   - the deploy key is not accepted, or is read-only
            #   - the repo does not exist, or the key has no access to it
            # It stops before sending anything, so the tag is never created, and
            # rules applied on a real push (eg. branch protection) are NOT checked.
            refspec = f"{tree.decode('utf-8').strip()}:refs/tags/aas2rto_access_check"
            push_cmd = [*git, "push", "--dry-run", "--force", remote_url, refspec]
            try:
                subprocess.check_output(
                    push_cmd, env=self._get_remote_env(), stderr=subprocess.STDOUT
                )
            except subprocess.CalledProcessError as e:
                output = (e.output or b"").decode("utf-8", errors="replace").strip()
                msg = (
                    f"Can't push to {remote_url} with deploy key "
                    f"{self.config['deploy_key_path']}:\n{output}\n"
                    f"Check the URL, the network, and that the deploy key was added "
                    f"to THIS repo (a key only works for one), with write access."
                )
                logger.error(msg)
                raise PermissionError(msg) from e

    def clone_existing_repo(self):
        remote_url = self.config["remote_url"]

        git_clone_command = f"git clone --depth 1 {remote_url} {self.web_base_path}"
        output = subprocess.check_output(
            shlex.split(git_clone_command), env=self._get_remote_env()
        )

        git_dir = self.web_base_path / ".git"
        if git_dir.exists():
            logger.info("cloned - success!")
        else:
            logger.warning("clone exited ok, but no cloned repo...")
        self.git_repo_status = "cloned"

    def init_new_git_repo(self):

        branch = self.config["branch"]

        git_init_cmd = f"git -C {self.web_base_path} init"
        logger.info(f"initialise git repo in {self.web_base_path}:\n    {git_init_cmd}")
        output = subprocess.check_output(shlex.split(git_init_cmd))

        git_branch_cmd = f"git -C {self.web_base_path} branch -m '{branch}'"
        branch_output = subprocess.check_output(shlex.split(git_branch_cmd))
        self.git_repo_status = "new_init"

    def _git_set_user_email(self):
        user_email = self.config["user_email"]

        git_email_cmd = f"git -C {self.web_base_path} config user.email {user_email}"
        cmd = shlex.split(git_email_cmd)
        return subprocess.check_output(cmd).decode("utf-8")

    def _git_add_remote(self):
        remote_name = self.config["remote_name"]
        remote_url = self.config["remote_url"]

        logger.info("set remote origin")
        git_add_remote_cmd = (
            f"git -C {self.web_base_path} remote add {remote_name} {remote_url}"
        )
        cmd = shlex.split(git_add_remote_cmd)
        return subprocess.check_output(cmd).decode("utf-8")

    def publish(self) -> bool:

        publish_interval = self.config["publish_interval"]
        elapsed = time.time() - self.last_publish_time
        if elapsed < publish_interval:
            msg = f"skip git publish: {elapsed:.1f}s<{publish_interval:.1f} required"
            logger.info(msg)
            return False

        logger.info("start git publish")
        try:
            self._git_add_all()
            self._git_commit()
            if self.use_remote:
                self._git_push()
        finally:
            # Set even on failure: back off for publish_interval before retrying.
            self.last_publish_time = time.time()  # NOT perf_counter, resets at boot.
        return True

    def _git_add_all(self):
        git_add_cmd = f"git -C {self.web_base_path} add --all"
        cmd = shlex.split(git_add_cmd)
        # CalledProcessError is caught in perform_all_publisher_tasks()
        return subprocess.check_output(cmd).decode("utf-8")

    def _git_commit(self, t_ref: Time = None):
        t_ref = t_ref or Time.now()

        # use shlex to allow space inside commit msg
        git_commit_cmd = (
            f"git -C {self.web_base_path} commit -m 'Update {t_ref.isot}' --allow-empty"
        )
        cmd = shlex.split(git_commit_cmd)
        # CalledProcessError is caught in perform_all_publisher_tasks()
        return subprocess.check_output(cmd).decode("utf-8")

    def _git_push(self):
        git_branch = self.config["branch"]
        remote_name = self.config["remote_name"]

        git_push_cmd = f"git -C {self.web_base_path} push --set-upstream {remote_name} {git_branch} --force"
        cmd = shlex.split(git_push_cmd)
        # CalledProcessError is caught in perform_all_publisher_tasks()
        return subprocess.check_output(cmd, env=self._get_remote_env()).decode("utf-8")

    def perform_all_publisher_tasks(self) -> PublisherResult:
        try:
            published = self.publish()
        except subprocess.CalledProcessError as e:
            msg = f"git publish failed (exit {e.returncode}): {e.cmd}"
            logger.error(msg)
            return PublisherResult(name=self.name, success=False, exc=e, detail=msg)

        if not published:
            detail = "skip: publish_interval not elapsed"
        elif not self.use_remote:
            detail = "committed only: use_remote=False"
        else:
            detail = None
        return PublisherResult(
            name=self.name, success=True, published=published, detail=detail
        )
