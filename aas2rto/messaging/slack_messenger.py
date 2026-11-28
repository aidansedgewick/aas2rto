import os
import warnings
from logging import getLogger
from pathlib import Path

try:
    import slack_sdk
    from slack_sdk import WebClient
    from slack_sdk.errors import SlackApiError
except Exception as e:
    slack_sdk = None

from aas2rto.exc import MissingRequiredConfigKeyError
from aas2rto.utils.config import check_missing_config_keys, check_unexpected_config_keys

logger = getLogger(__name__.split(".")[-1])


class SlackMessenger:
    required_config_parameters = ("token", "channel_id")
    default_config = {}
    expected_kwargs = (*required_config_parameters, *default_config.keys())
    config_comments = {
        "token": "Slack API token",
        "channel_id": "ID of the channel to post to",
    }

    def __init__(self, slack_config: dict):
        self.slack_config = slack_config
        check_unexpected_config_keys(
            self.slack_config, self.expected_kwargs, name="slack_config"
        )

        self.client = None  # stays as None if can't init.
        if slack_sdk is None:
            msg = "\033[31;1merror importing slack_sdk\033[0m"
            logger.error(msg)
            raise ModuleNotFoundError(msg)

        missing_config_keys = check_missing_config_keys(
            self.slack_config,
            self.required_config_parameters,
            name="slack_config",
            warn=False,
        )
        if missing_config_keys:
            msg = (
                "SlackMessenger config requires: "
                f"\033[0m{self.required_config_parameters}\033[0m"
                f"\n    Missing keys \033[031;1m{missing_config_keys}\033[0m"
            )
            raise MissingRequiredConfigKeyError(msg)

        self.token = self.slack_config.get("token", None)
        self.channel_id = self.slack_config.get("channel_id", None)

        try:
            self.client = WebClient(token=self.token)
        except Exception as e:
            logger.warning(f"during slack client init:\n{e}")
        return

    def send_messages(self, texts=None, img_paths=None, comment=None):
        if not isinstance(texts, list):
            texts = [texts]
        if not isinstance(img_paths, list):
            img_paths = [img_paths]

        if self.client is None:
            logger.warning("slack client did not initialise.")
            return

        for text in texts:
            if text is None:
                continue
            try:
                self.client.chat_postMessage(channel=self.channel_id, text=text)
            except SlackApiError as e:
                logger.warning(e)

        for img_path in img_paths:
            if img_path is None:
                continue
            with open(img_path, "rb") as img:
                try:
                    result = self.client.files_upload_v2(
                        channel=self.channel_id,
                        initial_comment=comment,
                        file=img,  # Path(img_path),
                    )
                except SlackApiError as e:
                    logger.warning(e)
        return
