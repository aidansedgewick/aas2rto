import asyncio
import pickle
import pytest
import string
import yaml
from pathlib import Path

import numpy as np

import matplotlib.pyplot as plt

import telegram

from aas2rto.exc import ConfigError, DeprecatedConfigKeyWarning, MissingKeysError
from aas2rto.messaging.base import BaseMessenger
from aas2rto.messaging.registry import messenger_registry
from aas2rto.messaging.result import MessengerResult
from aas2rto.messaging.telegram_messenger import TelegramMessenger


def write_image(filepath: Path):
    fig, ax = plt.subplots(figsize=(1, 1))
    fig.savefig(filepath)
    plt.close(fig)


class Test__TelegramInit:
    def test__telegram_init(self, telegram_config: dict):
        # Act
        msgr = TelegramMessenger(telegram_config)

        # Assert
        assert set(msgr.users.keys()) == set([101, 102, 901])
        assert set(msgr.admins.keys()) == set([901])

    def test__users_is_int(self, telegram_config: dict):
        # Arrange
        telegram_config["users"] = 201
        telegram_config["admins"] = 801

        # Act
        msgr = TelegramMessenger(telegram_config)

        # Assert
        assert set(msgr.users.keys()) == set([201, 801])
        assert msgr.users[201] == "unknown_user"
        assert msgr.users[801] == "unknown_admin"

        assert set(msgr.admins.keys()) == set([801])
        assert msgr.admins[801] == "unknown_admin"

    def test__deprecated_sudoers_warns(self, telegram_config: dict):
        # Arrange
        telegram_config["sudoers"] = telegram_config.pop("admins")

        # Act
        with pytest.warns(DeprecatedConfigKeyWarning):
            msgr = TelegramMessenger(telegram_config)

        # Assert
        assert set(msgr.admins.keys()) == set([901])
        assert "sudoers" in telegram_config  # user's config not modified

    def test__sudoers_and_admins_raises(self, telegram_config: dict):
        # Arrange
        telegram_config["sudoers"] = {902: "admin2"}

        # Act
        with pytest.raises(ConfigError):
            TelegramMessenger(telegram_config)

    def test__no_token_raises(self, telegram_config: dict):
        # Arrange
        telegram_config.pop("token")

        with pytest.raises(MissingKeysError):
            msgr = TelegramMessenger(telegram_config)

    def test__none_token_raises(self, telegram_config: dict):
        # Arrange
        telegram_config["token"] = None

        # Act
        with pytest.raises(MissingKeysError):
            TelegramMessenger(telegram_config)

    def test__bot_failing_returns_none(
        self, telegram_config: dict, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def get_bot_raises(*args, **kwargs):
            raise Exception()

        monkeypatch.setattr(TelegramMessenger, "get_bot", get_bot_raises)

        # Act
        with pytest.warns(UserWarning):
            msgr = TelegramMessenger(telegram_config)


class Test__GetBot:
    def test__get_bot(self, telegram_config: dict):
        # Arrange
        msgr = TelegramMessenger(telegram_config)

        # Act
        bot = msgr.get_bot()

        # Assert
        assert isinstance(bot, telegram.Bot)


class Test__ReadUsers:
    def test__file_none_no_fail(self, telegram_config: dict, tmp_path: Path):
        # Arrange
        assert "users_file" not in telegram_config
        msgr = TelegramMessenger(telegram_config)

        # Act
        new_users = msgr.read_users_file()

        # Assert
        assert isinstance(new_users, dict)
        assert len(new_users) == 0

    def test__missing_file_no_fail(self, telegram_config: dict, tmp_path: Path):
        # Arrange
        telegram_config["users_file"] = tmp_path / "new_users.yaml"
        msgr = TelegramMessenger(telegram_config)

        # Act
        new_users = msgr.read_users_file()

        # Assert
        assert isinstance(new_users, dict)
        assert len(new_users) == 0

    def test__read_new_users(self, telegram_config: dict, tmp_path: Path):
        # Arrange
        new_users = {301: "new_user301", 302: "new_user302"}
        users_path = tmp_path / "new_users.yaml"
        with open(users_path, "w+") as f:
            yaml.dump(new_users, f)

        telegram_config["users_file"] = users_path
        msgr = TelegramMessenger(telegram_config)

        # Act
        new_users = msgr.read_users_file()

        # Assert
        assert set(new_users.keys()) == set([301, 302])

    def test__read_empty_file(self, telegram_config: dict, tmp_path: Path):
        # Arrange
        users_path = tmp_path / "new_users.yaml"
        users_path.touch()
        telegram_config["users_file"] = users_path
        msgr = TelegramMessenger(telegram_config)

        # Act
        new_users = msgr.read_users_file()

        # Assert
        assert isinstance(new_users, dict)
        assert len(new_users) == 0


class Test__GetUsers:
    def test__no_users_file(self, telegram_config: dict):
        # Arrange
        msgr = TelegramMessenger(telegram_config)

        # Act
        users = msgr.get_users()

        # Assert
        assert set(users.keys()) == set([101, 102, 901])

    def test__with_users_file(self, telegram_config: dict, tmp_path: Path):
        # Arrange
        new_users = {301: "new_user301", 302: "new_user302"}
        users_path = tmp_path / "new_users.yaml"
        with open(users_path, "w+") as f:
            yaml.dump(new_users, f)

        telegram_config["users_file"] = users_path
        msgr = TelegramMessenger(telegram_config)

        # Act
        users = msgr.get_users()

        # Assert
        assert set(users.keys()) == set([101, 102, 901, 301, 302])

    def test__malformed_file_caught(self, telegram_config: dict, tmp_path: Path):
        # Arrange
        users_path = tmp_path / "new_users.yaml"
        with open(users_path, "wb+") as f:
            pickle.dump(np.arange(100), f)

        telegram_config["users_file"] = users_path
        msgr = TelegramMessenger(telegram_config)

        # Act
        with pytest.warns(UserWarning):
            users = msgr.get_users()

        # Assert
        assert set(users.keys()) == set([101, 102, 901])

    def test__empty_file(self, telegram_config: dict, tmp_path: Path):
        # Arrange
        users_path = tmp_path / "new_users.yaml"
        users_path.touch()

        telegram_config["users_file"] = users_path
        msgr = TelegramMessenger(telegram_config)

        # Act
        users = msgr.get_users()

        # Assert
        assert set(users.keys()) == set([101, 102, 901])


class Test__SendToUser:
    def test__send_single_text(self, telegram_msgr: TelegramMessenger):
        # Act
        sent = telegram_msgr.send_to_user(201, texts="some_message")
        # NOTE: this is with the monkeypatched object!

        # Assert
        assert len(sent) == 1
        assert sent[0]["msg_type"] == "text"
        assert sent[0]["user"] == 201

    def test__send_long_message(self, telegram_msgr: TelegramMessenger):
        # Arrange
        chars = list(string.ascii_lowercase) + [" "]
        msg = "".join(np.random.choice(chars, 4500))

        # Act
        sent = telegram_msgr.send_to_user(user=201, texts=msg)

        # Assert
        assert len(sent) == 2
        assert sent[0]["length"] == 4000
        assert sent[1]["length"] == 500

    def test__send_single_photo(self, telegram_msgr: TelegramMessenger, tmp_path: Path):
        # Arrange
        img_path = tmp_path / "img001.png"
        write_image(img_path)

        # Act
        sent = telegram_msgr.send_to_user(201, img_paths=img_path)
        # NOTE: this is with the monkeypatched object!

        # Assert
        assert len(sent) == 1
        assert sent[0]["msg_type"] == "single_photo"

    def test__send_media_group(self, telegram_msgr: TelegramMessenger, tmp_path: Path):
        # Arrange
        img_paths = []
        for ii in range(11):
            img_path = tmp_path / f"img{ii:03d}.png"
            write_image(img_path)
            img_paths.append(img_path)

        # Act
        sent = telegram_msgr.send_to_user(201, img_paths=img_paths)

        # Assert
        assert len(sent) == 2
        assert sent[0]["length"] == 10
        assert sent[0]["msg_type"] == "media_group"
        assert sent[1]["length"] == "n/a"
        assert sent[1]["msg_type"] == "single_photo"


class Test__MessageUsers:
    def test__single_text(self, telegram_msgr: TelegramMessenger):
        # Act
        sent, exc = telegram_msgr.message_users(texts="a message")

        # Assert
        assert len(sent) == 3
        assert sent[0]["user"] == 101
        assert sent[1]["user"] == 102
        assert sent[2]["user"] == 901

    def test__single_named_user(self, telegram_msgr: TelegramMessenger):

        # Act
        sent, exc = telegram_msgr.message_users(users=101, texts="a message")

        # Assert
        assert len(sent) == 1
        assert sent[0]["user"] == 101

    def test__send_single_photo(self, telegram_msgr: TelegramMessenger, tmp_path: Path):
        # Arrange
        img_path = tmp_path / "img001.png"
        write_image(img_path)

        # Act
        sent, exc = telegram_msgr.message_users(img_paths=img_path)

        # Arrange
        assert len(sent) == 3
        assert sent[0]["msg_type"] == "single_photo"
        assert sent[1]["msg_type"] == "single_photo"
        assert sent[2]["msg_type"] == "single_photo"

    def test__photo_path_as_str(self, telegram_msgr: TelegramMessenger, tmp_path: Path):
        # Arrange
        img_path = tmp_path / "img001.png"
        write_image(img_path)

        # Act
        sent, exc = telegram_msgr.message_users(img_paths=str(img_path))

        # Arrange
        assert len(sent) == 3
        assert sent[0]["msg_type"] == "single_photo"
        assert sent[1]["msg_type"] == "single_photo"
        assert sent[2]["msg_type"] == "single_photo"

    def test__send_multi_img(self, telegram_msgr: TelegramMessenger, tmp_path: Path):
        # Arrange
        img_path_001 = tmp_path / "img001.png"
        img_path_002 = tmp_path / "img002.png"
        img_paths = [img_path_001, img_path_002]
        for img_path in img_paths:
            write_image(img_path)

        # Act
        sent, exc = telegram_msgr.message_users(img_paths=img_paths)

        # Arrange
        assert len(sent) == 3
        assert sent[0]["msg_type"] == "media_group"
        assert sent[1]["msg_type"] == "media_group"
        assert sent[2]["msg_type"] == "media_group"

    def test__skip_missing_img(self, telegram_msgr: TelegramMessenger, tmp_path: Path):
        # Arrange
        img_path_001 = tmp_path / "img001.png"
        img_path_002 = tmp_path / "img002.png"
        img_path_003 = tmp_path / "img003.png"
        img_paths = [img_path_001, img_path_002, img_path_003]
        write_image(img_path_001)
        write_image(img_path_002)

        # Act
        sent, exc = telegram_msgr.message_users(img_paths=img_paths)

        # Arrange
        assert len(sent) == 3
        assert sent[0]["msg_type"] == "media_group"
        assert sent[0]["length"] == 2
        assert sent[1]["msg_type"] == "media_group"
        assert sent[0]["length"] == 2
        assert sent[2]["msg_type"] == "media_group"
        assert sent[0]["length"] == 2

        assert len(exc) == 1
        assert f"Image img003.png missing!" in exc[0]

    def test__send_to_admins(self, telegram_msgr: TelegramMessenger, tmp_path: Path):
        # Act
        sent, exc = telegram_msgr.message_users(users="admins", texts="some message")

        # Assert
        assert len(sent) == 1
        assert sent[0]["user"] == 901

    def test__exception_caught(self, telegram_msgr: TelegramMessenger):
        # Act
        with pytest.warns(UserWarning):
            # texts as list of non-str will fail!
            sent, exc = telegram_msgr.message_users(texts=[[]])

        # Assert
        assert len(sent) == 0
        assert len(exc) == 3

    def test__exc_in_send_to_user_caught(
        self, telegram_msgr: TelegramMessenger, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def patch_raise(*args, **kwargs):
            raise Exception()

        monkeypatch.setattr(telegram_msgr, "send_to_user", patch_raise)
        with pytest.raises(Exception):
            telegram_msgr.send_to_user(101, texts=["should fail..."])

        # Act
        with pytest.warns(UserWarning):
            telegram_msgr.message_users([101], texts=["exc will be caught!"])


class Test__TelegramBaseMessenger:
    def test__is_registered_base_messenger(self, telegram_msgr: TelegramMessenger):
        # Assert
        assert isinstance(telegram_msgr, BaseMessenger)
        assert messenger_registry.get("telegram") is TelegramMessenger

    def test__format_link(self, telegram_msgr: TelegramMessenger):
        # Act
        link = telegram_msgr.format_link("example.com/T00", text="T00")

        # Assert
        assert link == "<a href='https://example.com/T00'>T00</a>"

    def test__format_text_escapes_html(self, telegram_msgr: TelegramMessenger):
        # Act
        text = telegram_msgr.format_text("peak dt: <n/a> & mag > 18")

        # Assert
        assert text == "peak dt: &lt;n/a&gt; &amp; mag &gt; 18"


class Test__SendMessages:
    def test__all_users_sent(self, telegram_msgr: TelegramMessenger):
        # Act
        result = telegram_msgr.send_messages(texts="a message")

        # Assert
        assert isinstance(result, MessengerResult)
        assert result.name == "telegram"
        assert result.success
        assert result.sent
        assert result.detail is None

    def test__nothing_to_send(self, telegram_msgr: TelegramMessenger):
        # Act
        result = telegram_msgr.send_messages()

        # Assert
        assert result.success
        assert not result.sent

    def test__some_users_failed_is_success(
        self, telegram_msgr: TelegramMessenger, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        original_send_to_user = telegram_msgr.send_to_user

        def fail_for_user_102(user, **kwargs):
            if user == 102:
                raise RuntimeError("bot was blocked by the user")
            return original_send_to_user(user, **kwargs)

        monkeypatch.setattr(telegram_msgr, "send_to_user", fail_for_user_102)

        # Act
        with pytest.warns(UserWarning):
            result = telegram_msgr.send_messages(texts="a message")

        # Assert
        assert result.success  # Users 101 and 901 got it: don't resend.
        assert result.sent
        assert "for user 102 (user2)" in result.detail

    def test__all_users_failed(
        self, telegram_msgr: TelegramMessenger, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        def always_fail(user, **kwargs):
            raise RuntimeError("network down")

        monkeypatch.setattr(telegram_msgr, "send_to_user", always_fail)

        # Act
        with pytest.warns(UserWarning):
            result = telegram_msgr.send_messages(texts="a message")

        # Assert
        assert not result.success
        assert not result.sent
        assert "network down" in result.detail

    def test__missing_image_still_success(
        self, telegram_msgr: TelegramMessenger, tmp_path: Path
    ):
        # Act
        result = telegram_msgr.send_messages(
            texts="text", img_paths=tmp_path / "missing.png"
        )

        # Assert
        assert result.success  # Texts went out: don't resend them.
        assert "missing.png" in result.detail


class Test__SendAdminMessages:
    def test__admins_only(
        self, telegram_msgr: TelegramMessenger, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        recipients = []
        original_send_to_user = telegram_msgr.send_to_user

        def record_send_to_user(user, **kwargs):
            recipients.append(user)
            return original_send_to_user(user, **kwargs)

        monkeypatch.setattr(telegram_msgr, "send_to_user", record_send_to_user)

        # Act
        result = telegram_msgr.send_admin_messages(texts="crash")

        # Assert
        assert result.success
        assert result.sent
        assert recipients == [901]

    def test__sent_as_plain_text(self, telegram_msgr: TelegramMessenger):
        # Arrange
        text = "atlas: <class 'ValueError'>"

        # Act
        sent, exceptions = telegram_msgr.message_users(
            users="admins", texts=text, parse_mode=None
        )

        # Assert
        assert sent[0]["parse_mode"] is None
        assert sent[0]["text"] == text  # Not escaped

    def test__send_admin_messages_uses_plain_text(
        self, telegram_msgr: TelegramMessenger, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        parse_modes = []

        def record_parse_mode(user, parse_mode="HTML", **kwargs):
            parse_modes.append(parse_mode)
            return []

        monkeypatch.setattr(telegram_msgr, "send_to_user", record_parse_mode)

        # Act
        telegram_msgr.send_admin_messages(texts="crash")
        telegram_msgr.send_messages(texts="a message")

        # Assert
        assert parse_modes == [None, "HTML", "HTML", "HTML"]  # 1 admin, 3 users

    def test__error_report_is_plain_text(
        self, telegram_msgr: TelegramMessenger, monkeypatch: pytest.MonkeyPatch
    ):
        # Arrange
        error_reports = []

        def fail_unless_plain(user, parse_mode="HTML", **kwargs):
            if parse_mode is not None:
                raise ValueError("unsupported start tag")
            error_reports.append(user)
            return []

        monkeypatch.setattr(telegram_msgr, "send_to_user", fail_unless_plain)

        # Act
        with pytest.warns(UserWarning):
            telegram_msgr.message_users(texts="<n/a>")

        # Assert
        assert error_reports == [901]

    def test__no_admins(self, telegram_config: dict):
        # Arrange
        telegram_config["admins"] = {}
        msgr = TelegramMessenger(telegram_config)

        # Act
        result = msgr.send_admin_messages(texts="crash")

        # Assert
        assert result.success
        assert not result.sent
