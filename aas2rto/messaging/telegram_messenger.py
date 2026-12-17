from __future__ import annotations

import asyncio
import copy
import html
import time

# import requests
import traceback
import warnings
import yaml
from logging import getLogger
from pathlib import Path

from astropy.time import Time

from aas2rto.exc import MissingKeysError, MissingMediaWarning
from aas2rto.messaging.base import BaseMessenger
from aas2rto.messaging.registry import messenger_registry
from aas2rto.messaging.result import MessengerResult
from aas2rto.utils.common import chunk_list, format_link_as_html
from aas2rto.utils.config import (
    check_unexpected_config_keys,
    replace_deprecated_config_keys,
)

try:
    import telegram
except ModuleNotFoundError as e:
    telegram = None

logger = getLogger(__name__.split(".")[-1])


@messenger_registry.register()
class TelegramMessenger(BaseMessenger):
    name = "telegram"

    TEXT_CHUNK_MAX = 4000  # Telegram send fails if text has more than 4096 chars.
    MIN_MEDIA_GROUP_SIZE = 2  # see comment in send_to_user() function...
    MAX_MEDIA_GROUP_SIZE = 10  # ""       ""

    http_url = "https://api.telegram.org"

    required_config_parameters = ("token",)
    default_config = {
        "users": {},
        "admins": {},
        "users_file": None,
    }
    expected_kwargs = (*required_config_parameters, *default_config.keys())
    deprecated_config_keys = {"sudoers": "admins"}  # {old_key: new_key}
    config_comments = {
        "token": "Telegram bot token",
        "users": "{chat_id: name} of the people to message",
        "admins": "{chat_id: name}, also users. Receive crash reports",
        "users_file": "Path to a YAML file of further users, re-read as it changes",
    }

    def __init__(self, telegram_config: dict):
        self.telegram_config = replace_deprecated_config_keys(
            telegram_config, self.deprecated_config_keys, name="messaging.telegram"
        )
        check_unexpected_config_keys(
            self.telegram_config,
            self.expected_kwargs,
            name="telegram_config",
        )

        if telegram is None:
            msg = (
                "\033[31;1mtelegram module did not import correctly\033[0m.\n"
                "try \033[36;1mpython3 -m pip install python-telegram-bot\033[0m"
            )
            logger.error(msg)
            raise ModuleNotFoundError(msg)

        self.token = self.telegram_config.get("token", None)
        if self.token is None:
            msg = "telegram config missing required key \033[31;1mtoken\033[0m"
            logger.error(msg)
            raise MissingKeysError(msg)

        config = copy.deepcopy(self.default_config)  # Not shared between instances
        config.update(self.telegram_config)
        users = config["users"]
        admins = config["admins"]
        users_file = config["users_file"]

        if isinstance(users, int):
            users = [users]

        if isinstance(users, list):
            msg = (
                "in telegram config 'users', use a dict to give names!"
                "\n    eg. {01234567: 'user_001', 98765432: 'user_002'}"
            )
            logger.warning(msg)
            users = {u: "unknown_user" for u in users}
        self.users = users

        if isinstance(admins, int):
            admins = [admins]

        if isinstance(admins, list):
            admins = {u: self.users.get(u, "unknown_admin") for u in admins}
            unknown_admins = [
                uid for uid, name in admins.items() if name == "unknown_admin"
            ]
            if len(unknown_admins) > 0:
                msg = (
                    f"unknown_admins: {unknown_admins} "
                    "in telegram config 'admins', use a dict to give names!"
                    f"\n    eg. 01234567: 'admin_name'"
                )
                logger.warning(msg)
        self.admins = admins
        self.users.update(self.admins)

        if users_file is not None:
            self.users_file = Path(users_file)
        else:
            self.users_file = None

        if not self.users and self.users_file is None:
            msg = (
                "telegram config has no users, admins or users_file: "
                "no-one to message"
            )
            logger.warning(msg)

        # self.bot = None
        try:
            bot = self.get_bot()
        except Exception as e:
            msg = f"\033[31;1mduring telegram bot init\033[0m]:\n{e}"
            warnings.warn(UserWarning(msg))
            logger.error(msg)
        return

    def format_link(self, link: str, text: str = "", prefix: str = "https://") -> str:
        return format_link_as_html(link, text=text, prefix=prefix)

    def format_text(self, text: str) -> str:
        # Telegram refuses the whole message if it finds an unknown tag, eg. '<n/a>'
        return html.escape(text, quote=False)

    def send_messages(
        self,
        texts: str | list[str] = None,
        img_paths: Path | list[Path] = None,
    ) -> MessengerResult:
        sent_messages, exceptions = self.message_users(texts=texts, img_paths=img_paths)
        return self.build_messenger_result(sent_messages, exceptions)

    def send_admin_messages(self, texts: str | list[str] = None) -> MessengerResult:
        sent_messages, exceptions = self.message_users(
            users="admins", texts=texts, parse_mode=None
        )  # Plain text: tracebacks etc. contain eg. "<class 'ValueError'>"
        return self.build_messenger_result(sent_messages, exceptions)

    def build_messenger_result(
        self, sent_messages: list, exceptions: list[str]
    ) -> MessengerResult:
        """
        A success if at least one user received something (or there were no errors).
        One user who has blocked the bot shouldn't make every target be re-sent
        to everyone. Failures are listed in `detail`, and message_users() has
        already reported them to the admins.
        """
        detail = None
        if exceptions:
            detail = "\n    and\n".join(str(exception) for exception in exceptions)
        return MessengerResult(
            name=self.name,
            success=len(sent_messages) > 0 or len(exceptions) == 0,
            sent=len(sent_messages) > 0,
            detail=detail,
        )

    def get_bot(self):
        return telegram.Bot(token=self.token)

    def read_users_file(self):
        if self.users_file is not None:
            if self.users_file.exists():
                with open(self.users_file, "r") as f:
                    new_users = yaml.load(f, Loader=yaml.FullLoader)
                if isinstance(new_users, list):
                    new_users = {u: "unknown_user" for u in new_users}
                return new_users or {}
        return {}

    def get_users(self):
        """
        Return a COPY of users and the updated version, so that we can take people
        out of the users_file if we need to without killing the whole program
        """

        try:
            new_users = self.read_users_file()
        except Exception as e:
            new_users = {}
            msg = f"{type(e).__name__} in read_users_file {e}"
            logger.warning(msg)
            warnings.warn(UserWarning(msg))

        users = self.users.copy()
        users.update(new_users)
        return users

    def send_to_user(
        self,
        user,
        texts: list[str] = None,
        img_paths: list[Path] = None,
        caption=None,
        parse_mode: str | None = "HTML",
    ) -> list:
        texts = texts or []
        if isinstance(texts, str):
            texts = [texts]

        formatted_texts = []
        for text in texts:
            if len(text) > self.TEXT_CHUNK_MAX:
                # Telegram send fails if text has more than 4096 chars.
                text_split = [
                    text[ii : ii + self.TEXT_CHUNK_MAX]
                    for ii in range(0, len(text), self.TEXT_CHUNK_MAX)
                ]
                formatted_texts.extend(text_split)
            else:
                formatted_texts.append(text)
        texts = formatted_texts

        sent_messages = []
        for text in texts:
            bot = self.get_bot()
            try:
                sent = asyncio.run(
                    bot.send_message(
                        chat_id=user,
                        text=text,
                        disable_web_page_preview=True,
                        parse_mode=parse_mode,
                    )
                )
                sent_messages.append(sent)
            except ValueError:
                pass  # Catch weird co-routine error from py3.9

        # Some explainers...
        # Cannot use send_media_group() for list of imgs which has len==1
        # Cannot use open(img, "rb") [which has type bytes] in send_media_group()
        # Cannot use telegram.InputMediaPhoto in send_photo()

        img_paths = img_paths or []
        if isinstance(img_paths, str) or isinstance(img_paths, Path):
            img_paths = [Path(img_paths)]

        for img_chunk in chunk_list(img_paths, chunk_size=self.MAX_MEDIA_GROUP_SIZE):
            if len(img_chunk) >= self.MIN_MEDIA_GROUP_SIZE:
                media_list = []
                for img_path in img_chunk:
                    with open(img_path, "rb") as f:
                        img = f.read()
                    media_ii = telegram.InputMediaPhoto(img, filename=str(img_path))
                    media_list.append(media_ii)
                bot = self.get_bot()
                try:
                    sent = asyncio.run(
                        bot.send_media_group(
                            chat_id=user,
                            media=media_list,
                            parse_mode=parse_mode,
                        )
                    )
                    sent_messages.append(sent)
                except ValueError:
                    pass  # Catch weird co-routine error in py3.9
            else:
                # Cant use send_media_group() for one image.
                for img_path in img_chunk:
                    with open(img_path, "rb") as f:
                        img = f.read()
                    bot = self.get_bot()
                    try:
                        sent = asyncio.run(
                            bot.send_photo(
                                chat_id=user,
                                photo=img,
                                caption=caption,
                                parse_mode=parse_mode,
                            )
                        )
                        sent_messages.append(sent)
                    except ValueError:
                        pass  # Catch weird co-routine error in py3.9
        return sent_messages

    def message_users(
        self,
        users=None,
        texts: list[str] = None,
        img_paths: list[Path] = None,
        caption: str = None,
        parse_mode: str | None = "HTML",
    ) -> tuple[list, list]:
        if isinstance(users, int):
            users = [users]

        if isinstance(users, list):
            users = {u: "unknown_user" for u in users}

        if users is None:
            users = self.get_users()
        if users == "admins":
            users = self.admins

        if isinstance(img_paths, str):
            img_paths = Path(img_paths)

        if isinstance(img_paths, Path):
            img_paths = [img_paths]

        exceptions = []

        img_paths_to_send = []
        if img_paths is not None:
            for img_path in img_paths:
                if not Path(img_path).exists():
                    msg = f"Image {img_path.name} missing!"
                    logger.warning(msg)
                    exceptions.append(msg)
                else:
                    img_paths_to_send.append(img_path)

        sent_messages = []
        for user, user_label in users.items():
            try:
                sent = self.send_to_user(
                    user,
                    texts=texts,
                    img_paths=img_paths_to_send,
                    caption=caption,
                    parse_mode=parse_mode,
                )
                sent_messages.extend(sent)
            except telegram.error.TimedOut as e:
                msg = f"TimedOut error for user {user} ({user_label})"
                warnings.warn(UserWarning(msg))
                exceptions.append(msg)
            except Exception as e:
                tr = traceback.format_exc()
                msg = f"for user {user} ({user_label}):\n{tr}\n\n{e}\n\n"
                warnings.warn(UserWarning(msg))
                exceptions.append(msg)

        if len(exceptions) > 0:
            execption_str = "\n    and\n".join(e for e in exceptions)
            err_msg = "During message_users:\n\n" + execption_str
            for admin, user_label in self.admins.items():
                try:
                    self.send_to_user(admin, texts=err_msg, parse_mode=None)
                except Exception as e:
                    tr = traceback.format_exc()
                    logger.warning(
                        f"Exception while sending error report to telegram admin"
                        f" {admin} ({user_label})! {e}\n{tr}"
                    )
        return sent_messages, exceptions

    # def send_crash_report(self, info: str = None, t_ref: Time = None):
    #    tr = traceback.format_exc()
    #    self.message_users(users="admins", texts=[info, tr])
