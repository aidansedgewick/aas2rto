import pytest
from pathlib import Path

import astropy.time as Time

from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

from matplotlib import pyplot as plt

from aas2rto.exc import UnexpectedKeysWarning, MissingRequiredConfigKeyError
from aas2rto.messaging.base import BaseMessenger
from aas2rto.messaging.registry import messenger_registry
from aas2rto.messaging.result import MessengerResult
from aas2rto.messaging.slack_messenger import SlackMessenger
from aas2rto.target import Target


def write_image(filepath: Path):
    fig, ax = plt.subplots(figsize=(1, 1))
    fig.savefig(filepath)
    plt.close(fig)


class Test__SlackMsgrInit:
    def test__msgr_init(self, slack_config: dict):
        # Act
        msgr = SlackMessenger(slack_config)

        # Assert
        assert isinstance(msgr, BaseMessenger)
        assert isinstance(msgr.client, WebClient)

    def test__registered(self):
        # Assert
        assert messenger_registry.get("slack") is SlackMessenger

    def test__unexpected_key_warns(self, slack_config: dict):
        # Arrange
        slack_config["blah"] = 100.0

        # Act
        with pytest.warns(UnexpectedKeysWarning):
            msgr = SlackMessenger(slack_config)

        # Assert
        assert isinstance(msgr.client, WebClient)

    def test__missing_token_raises(self, slack_config: dict):
        # Arrange
        slack_config.pop("token")

        # Act
        with pytest.raises(MissingRequiredConfigKeyError):
            msgr = SlackMessenger(slack_config)

    def test__missing_channel_id_raises(self, slack_config: dict):
        # Arrange
        slack_config.pop("channel_id")

        # Act
        with pytest.raises(MissingRequiredConfigKeyError):
            msgr = SlackMessenger(slack_config)

    def test__no_slack_sdk_raises(self, slack_config: dict, monkeypatch):
        # Act
        with monkeypatch.context() as mc:
            mc.setattr("aas2rto.messaging.slack_messenger.slack_sdk", None)
            with pytest.raises(ModuleNotFoundError):
                msgr = SlackMessenger(slack_config)


class Test__FormatLink:
    def test__with_text(self, slack_msgr: SlackMessenger):
        # Act
        link = slack_msgr.format_link("example.com/T00", text="T00")

        # Assert
        assert link == "<https://example.com/T00|T00>"

    def test__without_text(self, slack_msgr: SlackMessenger):
        # Act
        link = slack_msgr.format_link("example.com/T00")

        # Assert
        assert link == "https://example.com/T00"


class Test__SendMessages:
    def test__send_str_text(self, slack_msgr: SlackMessenger):
        # Act
        result = slack_msgr.send_messages(texts="some message")

        # Assert
        assert isinstance(result, MessengerResult)
        assert result.name == "slack"
        assert result.success
        assert result.sent

    def test__send_text_list(self, slack_msgr: SlackMessenger, monkeypatch):
        # Arrange
        posted_texts = []

        def record_chat_postMessage(channel=None, text=None):
            posted_texts.append(text)

        monkeypatch.setattr(
            slack_msgr.client, "chat_postMessage", record_chat_postMessage
        )

        # Act
        result = slack_msgr.send_messages(texts=["message1", None, "message2"])

        # Assert
        assert result.success
        assert posted_texts == ["message1", "message2"]

    def test__send_nothing(self, slack_msgr: SlackMessenger):
        # Act
        result = slack_msgr.send_messages()

        # Assert
        assert result.success
        assert not result.sent

    def test__send_file(self, slack_msgr: SlackMessenger, tmp_path: Path):
        # Arrange
        filepath = tmp_path / "img01.png"
        write_image(filepath)

        # Act
        result = slack_msgr.send_messages(img_paths=filepath)

        # Assert
        assert result.success
        assert result.sent

    def test__send_file_list(
        self, slack_msgr: SlackMessenger, tmp_path: Path, monkeypatch
    ):
        # Arrange
        filepath01 = tmp_path / "img01.png"
        write_image(filepath01)
        filepath02 = tmp_path / "img02.png"
        write_image(filepath02)
        uploaded_names = []

        def record_files_upload_v2(channel=None, file=None):
            uploaded_names.append(Path(file.name).name)

        monkeypatch.setattr(
            slack_msgr.client, "files_upload_v2", record_files_upload_v2
        )

        # Act
        result = slack_msgr.send_messages(img_paths=[filepath01, str(filepath02)])

        # Assert
        assert result.success
        assert uploaded_names == ["img01.png", "img02.png"]

    def test__missing_file_still_success(
        self, slack_msgr: SlackMessenger, tmp_path: Path
    ):
        # Arrange
        missing_filepath = tmp_path / "missing.png"

        # Act
        result = slack_msgr.send_messages(texts="text", img_paths=missing_filepath)

        # Assert
        assert result.success  # Texts went out: don't resend them.
        assert result.sent
        assert "missing.png" in result.detail

    def test__client_none_fails(self, slack_msgr: SlackMessenger):
        # Arrange
        slack_msgr.client = None

        # Act
        result = slack_msgr.send_messages(texts="text")

        # Assert
        assert not result.success
        assert not result.sent


class Test__ApiErrors:
    def test__text_error_returned(self, raising_slack_msgr: SlackMessenger):
        # Act
        result = raising_slack_msgr.send_messages(texts="text")

        # Assert
        assert not result.success
        assert not result.sent
        assert isinstance(result.exc, SlackApiError)
        assert "after 0 sent" in result.detail

    def test__img_error_returned(
        self, raising_slack_msgr: SlackMessenger, tmp_path: Path
    ):
        # Arrange
        filepath = tmp_path / "img01.png"
        write_image(filepath)

        # Act
        result = raising_slack_msgr.send_messages(img_paths=filepath)

        # Assert
        assert not result.success
        assert isinstance(result.exc, SlackApiError)

    def test__stops_at_first_error(
        self, slack_msgr: SlackMessenger, tmp_path: Path, monkeypatch
    ):
        # Arrange
        filepath = tmp_path / "img01.png"
        write_image(filepath)
        calls = []

        def post_once_then_raise(channel=None, text=None):
            calls.append(text)
            if len(calls) > 1:
                raise SlackApiError("raised in mock function", 404)

        monkeypatch.setattr(slack_msgr.client, "chat_postMessage", post_once_then_raise)
        monkeypatch.setattr(slack_msgr.client, "files_upload_v2", None)  # not reached

        # Act
        result = slack_msgr.send_messages(texts=["t1", "t2", "t3"], img_paths=filepath)

        # Assert
        assert not result.success
        assert result.sent  # t1 went out
        assert calls == ["t1", "t2"]
        assert "after 1 sent" in result.detail
