import inspect
from pathlib import Path

import pytest

from aas2rto.web.publishers.base_ssh_publisher import BaseSshPublisher
from aas2rto.web.publishers.registry import MalformedPublisherError, PublisherRegistry

# Most BaseSshPublisher behaviour is tested through its subclasses
# (test__rsync_publisher.py, test__sshfs_rsync_publisher.py, test__sftp_publisher.py).


class MinimalSshPublisher(BaseSshPublisher):
    name = "minimal_ssh"

    def check_destination(self):
        pass

    def transfer(self):
        pass


class Test__Abstract:
    def test__base_is_abstract(self):
        # Assert
        assert inspect.isabstract(BaseSshPublisher)

    def test__base_cannot_be_registered(self):
        # Arrange
        registry = PublisherRegistry()

        # Act
        with pytest.raises(MalformedPublisherError):
            registry._register_publisher(BaseSshPublisher)

    def test__minimal_subclass_can_be_registered(self):
        # Arrange
        registry = PublisherRegistry()

        # Act
        registry._register_publisher(MinimalSshPublisher)

        # Assert
        assert registry.get("minimal_ssh") is MinimalSshPublisher

    def test__minimal_subclass_init(self, tmp_path: Path):
        # Arrange
        config = {
            "remote_destination": "example_remote:path/",
            "verify_connection": False,
        }

        # Act
        publisher = MinimalSshPublisher(config, tmp_path)

        # Assert
        assert publisher.remote_host == "example_remote"
        assert publisher.config["publish_interval"] == 1800.0  # From default_config
