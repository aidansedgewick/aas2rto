from __future__ import annotations  # must be first import

import inspect
from typing import Type

from aas2rto.exc import AlreadyRegisteredError, RegistrationError
from aas2rto.messaging.base import BaseMessenger


class NotAMessengerError(RegistrationError):
    pass


class MalformedMessengerError(RegistrationError):
    pass


class MessengerRegistry:

    ### Same design as QueryManagerRegistry and PublisherRegistry:
    ### no mutable _registry = {} class attr and classmethod, so that
    ### isolated registries are possible (eg. in tests).

    def __init__(self) -> None:
        self._registry: dict[str, Type[BaseMessenger]] = {}

    # NOT a class method - used as the decorator
    def register(self):
        def decorator(messenger_class: Type[BaseMessenger]):
            return self._register_messenger(messenger_class)  # Still return type.

        return decorator

    def _register_messenger(self, messenger_class: Type[BaseMessenger]):
        # Normal method "inline" syntax useful for tests

        # Is it a subclass of BaseMessenger?
        # (isclass check first: issubclass raises TypeError for non-classes)
        if not (
            inspect.isclass(messenger_class)
            and issubclass(messenger_class, BaseMessenger)
        ):
            name = getattr(messenger_class, "__name__", repr(messenger_class))
            msg = (
                "MessengerRegistry can only register types that inherit "
                f"from BaseMessenger, not '{name}'"
            )
            raise NotAMessengerError(msg)

        # Are all of the abstract methods defined?
        if inspect.isabstract(messenger_class):
            abcs = "\n".join(
                f"    - '{m}'" for m in messenger_class.__abstractmethods__
            )
            cls_name = messenger_class.__name__
            raise MalformedMessengerError(
                f"'{cls_name}' has unimplemented abstract methods/properties:\n{abcs}"
            )

        # Has something different already been registered with this name?
        messenger_name = messenger_class.name
        existing = self._registry.get(messenger_name)
        if existing is not None and existing is not messenger_class:
            msg = (
                f"messenger '{messenger_name}' ({messenger_class.__name__}) "
                f"is already registered as {existing.__name__}"
            )
            raise AlreadyRegisteredError(msg)

        # ...now actually register.
        self._registry[messenger_name] = messenger_class
        return messenger_class

    def get(self, messenger_name: str) -> Type[BaseMessenger] | None:
        return self._registry.get(messenger_name)

    def all(self) -> dict[str, Type[BaseMessenger]]:
        return self._registry

    def __contains__(self, messenger_name: str) -> bool:
        return messenger_name in self._registry

    def __len__(self) -> int:
        return len(self._registry)


messenger_registry = MessengerRegistry()  # instantiate HERE
