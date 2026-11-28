from __future__ import annotations

import pytest

from aas2rto import exc
from aas2rto.web.publishers.base import BasePublisher
from aas2rto.web.publishers.registry import PublisherRegistry, publisher_registry
from aas2rto.web.publishers.result import PublisherResult

from aas2rto.web.publishers.registry import (
    AlreadyRegisteredError,
    MalformedPublisherError,
    NotAPublisherError,
)  # Separate import of Exc's


@pytest.fixture
def mock_registry():
    return PublisherRegistry()


class MockPublisher(BasePublisher):
    name = "mock_publisher"

    def publish(self):
        return True

    def perform_all_publisher_tasks(self):
        return PublisherResult(name=self.name, success=True)


class Test__PublisherRegistrySingleton:
    def test__singleton_instance(self):
        # Assert
        assert isinstance(publisher_registry, PublisherRegistry)

    def test__singleton_has_publishers_registered(self):
        # Assert
        assert "git" in publisher_registry
        assert "vercel" in publisher_registry
        assert "rsync" in publisher_registry
        assert "rsync_sshfs" in publisher_registry
        assert "sftp" in publisher_registry


class Test__RegisteringNew:
    def test__new_registry_empty(self):
        # Act
        registry = PublisherRegistry()

        # Assert
        assert set(registry.all()) == set()  # Nothing!

    def test__register_new_class_decorator(self, mock_registry: PublisherRegistry):
        # Act

        # Only test decorator here, elsewhere use (private) inline syntax
        @mock_registry.register()
        class DecoratedMockPublisher(BasePublisher):
            name = "mock_publisher"

            def publish(self):
                return True

            def perform_all_publisher_tasks(self):
                return PublisherResult(name=self.name, success=True)

        # Assert
        assert set(mock_registry.all()) == set(["mock_publisher"])
        assert mock_registry.get("mock_publisher") is DecoratedMockPublisher

    def test__register_inline(self, mock_registry: PublisherRegistry):
        # Act
        returned = mock_registry._register_publisher(MockPublisher)

        # Assert
        assert returned is MockPublisher  # Still returns type, as decorator needs.
        assert set(mock_registry.all()) == set(["mock_publisher"])
        assert "mock_publisher" in mock_registry
        assert len(mock_registry) == 1

    def test__reregister_same_no_raises(self, mock_registry: PublisherRegistry):
        # Arrange
        mock_registry._register_publisher(MockPublisher)

        # Act
        mock_registry._register_publisher(MockPublisher)

        # Assert
        assert len(mock_registry) == 1

    def test__reregister_new_raises(self, mock_registry: PublisherRegistry):
        # Arrange
        mock_registry._register_publisher(MockPublisher)

        class OtherMockPublisher(BasePublisher):
            name = "mock_publisher"  # The same as before!

            def publish(self):
                return True

            def perform_all_publisher_tasks(self):
                return PublisherResult(name=self.name, success=True)

        assert MockPublisher is not OtherMockPublisher

        # Act
        with pytest.raises(AlreadyRegisteredError):
            mock_registry._register_publisher(OtherMockPublisher)

    def test__not_a_publisher_raises(self, mock_registry: PublisherRegistry):
        # Arrange
        class SomeNonPublisher:
            pass

        # Assert
        with pytest.raises(NotAPublisherError):
            mock_registry._register_publisher(SomeNonPublisher)

    def test__not_a_class_raises(self, mock_registry: PublisherRegistry):
        # Assert
        with pytest.raises(NotAPublisherError):
            mock_registry._register_publisher("not_a_class")

    def test__register_no_name_publisher_fails(self, mock_registry: PublisherRegistry):
        # Arrange
        class NoNamePublisher(BasePublisher):
            def publish(self):
                return True

            def perform_all_publisher_tasks(self):
                return PublisherResult(name=self.name, success=True)

        # Assert
        with pytest.raises(MalformedPublisherError):
            mock_registry._register_publisher(NoNamePublisher)

    def test__register_no_publish_method_fails(self, mock_registry: PublisherRegistry):
        # Arrange
        class NoPublishPublisher(BasePublisher):
            name = "no_publish"

            def perform_all_publisher_tasks(self):
                return PublisherResult(name=self.name, success=True)

        # Assert
        with pytest.raises(MalformedPublisherError):
            mock_registry._register_publisher(NoPublishPublisher)

    def test__get_unknown_returns_none(self, mock_registry: PublisherRegistry):
        # Assert
        assert mock_registry.get("unknown") is None


class Test__PublisherResult:
    def test__defaults(self):
        # Act
        result = PublisherResult(name="mock_publisher", success=True)

        # Assert
        assert result.published is False
        assert result.exc is None
        assert result.detail is None

    def test__mock_publisher_returns_result(self):
        # Act
        result = MockPublisher().perform_all_publisher_tasks()

        # Assert
        assert isinstance(result, PublisherResult)
        assert result.name == "mock_publisher"


class Test__SharedExceptions:
    def test__already_registered_is_shared(self):
        # Assert - same class as QueryManagerRegistry uses, from aas2rto.exc
        assert AlreadyRegisteredError is exc.AlreadyRegisteredError

    def test__publisher_errors_are_registration_errors(self):
        # Assert
        assert issubclass(NotAPublisherError, exc.RegistrationError)
        assert issubclass(MalformedPublisherError, exc.RegistrationError)
