from __future__ import annotations

import abc
from pathlib import Path

from aas2rto.messaging.result import MessengerResult


def normalise_to_list(value: str | Path | list | tuple | None) -> list:
    """None -> [], a single str/Path -> [value], list/tuple -> list without Nones."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [item for item in value if item is not None]
    return [value]


class BaseMessenger(abc.ABC):
    """
    The base class for all messengers.
    A messenger sends the info messages (text) and lightcurve plots (images) for
    each target to somewhere people will see them (a Telegram chat, a Slack channel,
    an ntfy topic...).

    __init__ is NOT abstract, as for BasePublisher. By convention, messengers are
    initialised with `(config: dict)`, where config is `messaging.<name>`.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Class attribute - the NAME of the messenger eg. 'telegram', 'ntfy', ...
        This is also the key for this messenger's config in `messaging`."""

    @abc.abstractmethod
    def format_link(self, link: str, text: str = "", prefix: str = "https://") -> str:
        """format_link(self, link, text="", prefix="https://") -> str

        Format a link for this messenger, eg. as HTML for Telegram.
        Passed as `link_formatter` to `Target.get_info_lines()`, so has the same
        signature as `aas2rto.utils.common.format_link_as_html`.

        A method rather than a class attribute, so that it can depend on config
        (eg. `NtfyMessenger` only writes Markdown links if `markdown: true`).
        """

    def format_text(self, text: str) -> str:
        """format_text(self, text) -> str

        Escape any characters in plain text which are special for this messenger,
        eg. '<' for Telegram (sent as HTML). NOT for text with links already in it.
        Passed as `text_formatter` to `Target.get_info_lines()`.
        Not abstract: the default is to leave text as it is.
        """
        return text

    @abc.abstractmethod
    def send_messages(
        self,
        texts: str | list[str] = None,
        img_paths: Path | list[Path] = None,
    ) -> MessengerResult:
        """send_messages(self, texts=None, img_paths=None) -> MessengerResult

        Send texts, then images, to the normal recipients of this messenger.

        Expected failures (eg. network errors, an error response from the API) should
        be caught here and returned as
        `MessengerResult(name=self.name, success=False, exc=...)`,
        so that the MessagingManager knows not to update `target.last_message_time`.
        Unexpected exceptions should still propagate.
        """

    def send_admin_messages(self, texts: str | list[str] = None) -> MessengerResult:
        """send_admin_messages(self, texts=None) -> MessengerResult

        Send texts (eg. crash reports) to admins only.
        Not abstract: messengers without an admin channel don't need to override this.
        """
        return MessengerResult(
            name=self.name,
            success=True,
            sent=False,
            detail=f"{self.name} has no admin channel",
        )
