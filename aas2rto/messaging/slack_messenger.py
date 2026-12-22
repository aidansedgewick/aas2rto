from __future__ import annotations

from logging import getLogger
from pathlib import Path

try:
    import slack_sdk
    from slack_sdk import WebClient
    from slack_sdk.errors import SlackApiError
except Exception as e:
    slack_sdk = None

from aas2rto.exc import MissingRequiredConfigKeyError
from aas2rto.messaging.base import BaseMessenger, normalise_to_list
from aas2rto.messaging.registry import messenger_registry
from aas2rto.messaging.result import MessengerResult
from aas2rto.utils.common import format_link_as_markdown
from aas2rto.utils.config import merge_config

logger = getLogger(__name__.split(".")[-1])


@messenger_registry.register()
class SlackMessenger(BaseMessenger):
    name = "slack"

    required_config_parameters = ("token", "channel_id")
    default_config = {}
    expected_kwargs = (*required_config_parameters, *default_config.keys())
    config_comments = {
        "token": "Slack API token",
        "channel_id": "ID of the channel to post to",
    }

    def __init__(self, slack_config: dict):
        self.config = merge_config(
            self.default_config,
            slack_config,
            name="messaging.slack",
            required=self.required_config_parameters,
            missing_exc_class=MissingRequiredConfigKeyError,
        )
        self.slack_config = self.config  # Old name, kept for compatibility.

        self.client = None  # stays as None if can't init.
        if slack_sdk is None:
            msg = "\033[31;1merror importing slack_sdk\033[0m"
            logger.error(msg)
            raise ModuleNotFoundError(msg)

        self.token = self.config["token"]
        self.channel_id = self.config["channel_id"]

        try:
            self.client = WebClient(token=self.token)
        except Exception as e:
            logger.warning(f"during slack client init:\n{e}")
        return

    def format_link(self, link: str, text: str = "", prefix: str = "https://") -> str:
        # Slack 'mrkdwn' <url|text>, which format_link_as_markdown writes.
        return format_link_as_markdown(link, text=text, prefix=prefix)

    def send_messages(
        self,
        texts: str | list[str] = None,
        img_paths: Path | list[Path] = None,
    ) -> MessengerResult:
        """Post texts, then upload images, to the channel.
        Stops at the first SlackApiError, as for NtfyMessenger."""

        if self.client is None:
            detail = "slack client did not initialise"
            logger.warning(detail)
            return MessengerResult(name=self.name, success=False, detail=detail)

        existing_img_paths = []
        missing_img_paths = []
        for img_path in normalise_to_list(img_paths):
            img_path = Path(img_path)
            if img_path.exists():
                existing_img_paths.append(img_path)
            else:
                missing_img_paths.append(img_path)
        if missing_img_paths:
            # The texts still go out: treating this as a failure would resend them.
            logger.warning(f"images missing: {[p.name for p in missing_img_paths]}")

        n_sent = 0
        try:
            for text in normalise_to_list(texts):
                self.client.chat_postMessage(channel=self.channel_id, text=text)
                n_sent = n_sent + 1

            for img_path in existing_img_paths:
                with open(img_path, "rb") as img:
                    self.client.files_upload_v2(channel=self.channel_id, file=img)
                n_sent = n_sent + 1
        except SlackApiError as e:
            detail = f"SlackApiError after {n_sent} sent: {e}"
            logger.error(f"slack channel '{self.channel_id}': {detail}")
            return MessengerResult(
                name=self.name,
                success=False,
                sent=n_sent > 0,
                exc=e,
                detail=detail,
            )

        detail = None
        if missing_img_paths:
            detail = "missing images: " + ", ".join(str(p) for p in missing_img_paths)
        return MessengerResult(
            name=self.name, success=True, sent=n_sent > 0, detail=detail
        )
