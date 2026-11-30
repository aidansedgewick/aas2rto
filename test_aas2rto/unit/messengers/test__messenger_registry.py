from __future__ import annotations

from pathlib import Path

import pytest

from aas2rto import exc
from aas2rto.messaging.base import BaseMessenger, normalise_to_list
from aas2rto.messaging.registry import MessengerRegistry, messenger_registry
from aas2rto.messaging.result import MessengerResult

from aas2rto.messaging.registry import (
    AlreadyRegisteredError,
    MalformedMessengerError,
    NotAMessengerError,
)  # Separate import of Exc's


@pytest.fixture
def mock_registry() -> MessengerRegistry:
    return MessengerRegistry()


class MockMessenger(BaseMessenger):
    name = "mock_messenger"

    def format_link(self, link: str, text: str = "", prefix: str = "https://") -> str:
        return f"{prefix}{link}"

    def send_messages(
        self, texts: str | list[str] = None, img_paths: Path | list[Path] = None
    ) -> MessengerResult:
        return MessengerResult(name=self.name, success=True)


class Test__MessengerRegistrySingleton:
    def test__singleton_instance(self):
        # Assert
        assert isinstance(messenger_registry, MessengerRegistry)

    def test__singleton_has_messengers_registered(self):
        # Assert
        assert "ntfy" in messenger_registry


class Test__RegisteringNew:
    def test__new_registry_empty(self):
        # Act
        registry = MessengerRegistry()

        # Assert
        assert set(registry.all()) == set()  # Nothing!

    def test__register_new_class_decorator(self, mock_registry: MessengerRegistry):
        # Act

        # Only test decorator here, elsewhere use (private) inline syntax
        @mock_registry.register()
        class DecoratedMockMessenger(BaseMessenger):
            name = "mock_messenger"

            def format_link(
                self, link: str, text: str = "", prefix: str = "https://"
            ) -> str:
                return f"{prefix}{link}"

            def send_messages(
                self, texts: str | list[str] = None, img_paths: Path | list[Path] = None
            ) -> MessengerResult:
                return MessengerResult(name=self.name, success=True)

        # Assert
        assert set(mock_registry.all()) == set(["mock_messenger"])
        assert mock_registry.get("mock_messenger") is DecoratedMockMessenger

    def test__register_inline(self, mock_registry: MessengerRegistry):
        # Act
        returned = mock_registry._register_messenger(MockMessenger)

        # Assert
        assert returned is MockMessenger  # Still returns type, as decorator needs.
        assert set(mock_registry.all()) == set(["mock_messenger"])
        assert "mock_messenger" in mock_registry
        assert len(mock_registry) == 1

    def test__reregister_same_no_raises(self, mock_registry: MessengerRegistry):
        # Arrange
        mock_registry._register_messenger(MockMessenger)

        # Act
        mock_registry._register_messenger(MockMessenger)

        # Assert
        assert len(mock_registry) == 1

    def test__reregister_new_raises(self, mock_registry: MessengerRegistry):
        # Arrange
        mock_registry._register_messenger(MockMessenger)

        class OtherMockMessenger(MockMessenger):
            name = "mock_messenger"  # The same as before!

        assert MockMessenger is not OtherMockMessenger

        # Act
        with pytest.raises(AlreadyRegisteredError):
            mock_registry._register_messenger(OtherMockMessenger)

    def test__not_a_messenger_raises(self, mock_registry: MessengerRegistry):
        # Arrange
        class SomeNonMessenger:
            pass

        # Assert
        with pytest.raises(NotAMessengerError):
            mock_registry._register_messenger(SomeNonMessenger)

    def test__not_a_class_raises(self, mock_registry: MessengerRegistry):
        # Assert
        with pytest.raises(NotAMessengerError):
            mock_registry._register_messenger("not_a_class")

    def test__register_no_name_messenger_fails(self, mock_registry: MessengerRegistry):
        # Arrange
        class NoNameMessenger(BaseMessenger):
            def format_link(
                self, link: str, text: str = "", prefix: str = "https://"
            ) -> str:
                return f"{prefix}{link}"

            def send_messages(
                self, texts: str | list[str] = None, img_paths: Path | list[Path] = None
            ) -> MessengerResult:
                return MessengerResult(name="no_name", success=True)

        # Assert
        with pytest.raises(MalformedMessengerError):
            mock_registry._register_messenger(NoNameMessenger)

    def test__register_no_send_messages_fails(self, mock_registry: MessengerRegistry):
        # Arrange
        class NoSendMessenger(BaseMessenger):
            name = "no_send"

            def format_link(
                self, link: str, text: str = "", prefix: str = "https://"
            ) -> str:
                return f"{prefix}{link}"

        # Assert
        with pytest.raises(MalformedMessengerError):
            mock_registry._register_messenger(NoSendMessenger)

    def test__register_no_format_link_fails(self, mock_registry: MessengerRegistry):
        # Arrange
        class NoFormatLinkMessenger(BaseMessenger):
            name = "no_format_link"

            def send_messages(
                self, texts: str | list[str] = None, img_paths: Path | list[Path] = None
            ) -> MessengerResult:
                return MessengerResult(name=self.name, success=True)

        # Assert
        with pytest.raises(MalformedMessengerError):
            mock_registry._register_messenger(NoFormatLinkMessenger)

    def test__get_unknown_returns_none(self, mock_registry: MessengerRegistry):
        # Assert
        assert mock_registry.get("unknown") is None


class Test__BaseMessenger:
    def test__default_send_admin_messages(self):
        # Act
        result = MockMessenger().send_admin_messages(texts="crash")

        # Assert
        assert result.success is True
        assert result.sent is False
        assert "no admin channel" in result.detail

    def test__normalise_to_list(self):
        # Assert
        assert normalise_to_list(None) == []
        assert normalise_to_list("text") == ["text"]
        assert normalise_to_list(["a", None, "b"]) == ["a", "b"]
        assert normalise_to_list(("a",)) == ["a"]


class Test__MessengerResult:
    def test__defaults(self):
        # Act
        result = MessengerResult(name="mock_messenger", success=True)

        # Assert
        assert result.sent is False
        assert result.exc is None
        assert result.detail is None


class Test__SharedExceptions:
    def test__already_registered_is_shared(self):
        # Assert - same class as the QM and publisher registries use
        assert AlreadyRegisteredError is exc.AlreadyRegisteredError

    def test__messenger_errors_are_registration_errors(self):
        # Assert
        assert issubclass(NotAMessengerError, exc.RegistrationError)
        assert issubclass(MalformedMessengerError, exc.RegistrationError)
