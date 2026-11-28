from __future__ import annotations  # must be first import

import inspect
from typing import Type

from aas2rto.exc import AlreadyRegisteredError, RegistrationError
from aas2rto.web.publishers.base import BasePublisher


class NotAPublisherError(RegistrationError):
    pass


class MalformedPublisherError(RegistrationError):
    pass


class PublisherRegistry:

    ### Same design as QueryManagerRegistry:
    ### no mutable _registry = {} class attr and classmethod, so that
    ### isolated registries are possible (eg. in tests).

    def __init__(self) -> None:
        self._registry: dict[str, Type[BasePublisher]] = {}

    # NOT a class method - used as the decorator
    def register(self):
        def decorator(publisher_class: Type[BasePublisher]):
            return self._register_publisher(publisher_class)  # Still return type.

        return decorator

    def _register_publisher(self, publisher_class: Type[BasePublisher]):
        # Normal method "inline" syntax useful for tests

        # Is it a subclass of BasePublisher?
        # (isclass check first: issubclass raises TypeError for non-classes)
        if not (
            inspect.isclass(publisher_class)
            and issubclass(publisher_class, BasePublisher)
        ):
            name = getattr(publisher_class, "__name__", repr(publisher_class))
            msg = (
                "PublisherRegistry can only register types that inherit "
                f"from BasePublisher, not '{name}'"
            )
            raise NotAPublisherError(msg)

        # Are all of the abstract methods defined?
        if inspect.isabstract(publisher_class):
            abcs = "\n".join(
                f"    - '{m}'" for m in publisher_class.__abstractmethods__
            )
            cls_name = publisher_class.__name__
            raise MalformedPublisherError(
                f"'{cls_name}' has unimplemented abstract methods/properties:\n{abcs}"
            )

        # Has something different already been registered with this name?
        publisher_name = publisher_class.name
        existing = self._registry.get(publisher_name)
        if existing is not None and existing is not publisher_class:
            msg = (
                f"publisher '{publisher_name}' ({publisher_class.__name__}) "
                f"is already registered as {existing.__name__}"
            )
            raise AlreadyRegisteredError(msg)

        # ...now actually register.
        self._registry[publisher_name] = publisher_class
        return publisher_class

    def get(self, publisher_name: str) -> Type[BasePublisher] | None:
        return self._registry.get(publisher_name)

    def all(self) -> dict[str, Type[BasePublisher]]:
        return self._registry

    def __contains__(self, publisher_name: str) -> bool:
        return publisher_name in self._registry

    def __len__(self) -> int:
        return len(self._registry)


publisher_registry = PublisherRegistry()  # instantiate HERE
