from __future__ import annotations

import copy
from email.header import Header
from logging import getLogger
from pathlib import Path

import requests

from aas2rto.exc import ConfigError, MissingRequiredConfigKeyError
from aas2rto.messaging.base import BaseMessenger, normalise_to_list
from aas2rto.messaging.registry import messenger_registry
from aas2rto.messaging.result import MessengerResult
from aas2rto.utils.config import check_missing_config_keys, check_unexpected_config_keys

logger = getLogger("ntfy_messenger")

VALID_PRIORITIES = (1, 2, 3, 4, 5, "min", "low", "default", "high", "max", "urgent")


def encode_header_value(value: str) -> str:
    """ntfy accepts UTF-8 headers, but not every HTTP library sends them correctly.
    Non-ASCII values (eg. 'α' or an emoji in a title) are RFC 2047 encoded,
    which ntfy decodes."""
    if value.isascii():
        return value
    # email.header.Header is the stdlib's RFC 2047 encoder (http.client sends latin-1)
    return Header(value, "utf-8").encode()


def split_text_by_bytes(text: str, max_bytes: int) -> list[str]:
    """Split text into chunks of at most max_bytes (UTF-8), at line breaks if possible.
    A single line longer than max_bytes is split between characters."""
    chunks = []
    current_chunk = ""
    for line in text.splitlines(keepends=True):
        if len((current_chunk + line).encode("utf-8")) <= max_bytes:
            current_chunk = current_chunk + line
            continue
        if current_chunk:
            chunks.append(current_chunk)
            current_chunk = ""
        while len(line.encode("utf-8")) > max_bytes:
            split_index = max_bytes
            while len(line[:split_index].encode("utf-8")) > max_bytes:
                split_index = split_index - 1  # multi-byte characters
            chunks.append(line[:split_index])
            line = line[split_index:]
        current_chunk = line
    if current_chunk:
        chunks.append(current_chunk)
    chunks = [chunk.rstrip("\n") for chunk in chunks]
    return [chunk for chunk in chunks if chunk]  # A lone "\n" line would be empty.


@messenger_registry.register()
class NtfyMessenger(BaseMessenger):
    """Send messages to an ntfy topic (https://ntfy.sh, or a self-hosted server).

    Uses the plain HTTP API with `requests`, so needs no extra dependencies.
    Texts are POSTed to the topic URL; images are PUT as attachments.
    """

    name = "ntfy"

    # ntfy turns a message body longer than this into an 'attachment.txt' file.
    MAX_MESSAGE_BYTES = 4096

    required_config_parameters = ("topic",)
    default_config = {
        "server_url": "https://ntfy.sh",
        "access_token": None,
        "admin_topic": None,
        "title": None,
        "priority": 3,
        "tags": [],
        "markdown": False,
        "timeout_seconds": 10.0,
    }
    expected_kwargs = (*required_config_parameters, *default_config.keys())
    config_comments = {
        "topic": "Topic to publish to. On ntfy.sh, anyone with the name can read it",
        "server_url": "ntfy server, eg. a self-hosted one",
        "access_token": "Access token (tk_...) for reserved/protected topics",
        "admin_topic": "Topic for crash reports. Protect it: tracebacks show paths",
        "title": "Notification title (ntfy shows the topic if not set)",
        "priority": "1 (min) to 5 (max), or min/low/default/high/max",
        "tags": "List of tags; emoji short codes (eg. 'telescope') show as emoji",
        "markdown": "Send Markdown (not rendered in every ntfy app)",
        "timeout_seconds": "Timeout for each request to the server",
    }

    def __init__(self, ntfy_config: dict):
        check_missing_config_keys(
            ntfy_config,
            self.required_config_parameters,
            name="messaging.ntfy",
            raise_exc=True,
            exc_class=MissingRequiredConfigKeyError,
        )
        check_unexpected_config_keys(
            ntfy_config, self.expected_kwargs, name="messaging.ntfy"
        )

        self.config = copy.deepcopy(self.default_config)  # Not shared between instances
        self.config.update(ntfy_config)

        priority = self.config["priority"]
        if priority not in VALID_PRIORITIES:
            msg = (
                f"messaging.ntfy.priority must be one of {VALID_PRIORITIES}, "
                f"not {priority!r}"
            )
            raise ConfigError(msg)

        if isinstance(self.config["tags"], str):
            self.config["tags"] = [self.config["tags"]]

        self.server_url = self.config["server_url"].rstrip("/")

    def get_topic_url(self, topic: str) -> str:
        return f"{self.server_url}/{topic}"

    def format_link(self, link: str, text: str = "", prefix: str = "https://") -> str:
        url = f"{prefix}{link}"
        if self.config["markdown"] and text:
            return f"[{text}]({url})"
        return url  # ntfy apps make plain URLs clickable.

    def build_headers(
        self, priority: int | str = None, tags: list[str] = None
    ) -> dict[str, str]:
        headers = {"Priority": str(priority or self.config["priority"])}

        tags = self.config["tags"] if tags is None else tags
        if tags:
            headers["Tags"] = encode_header_value(",".join(tags))

        if self.config["title"] is not None:
            headers["Title"] = encode_header_value(self.config["title"])

        if self.config["access_token"] is not None:
            headers["Authorization"] = f"Bearer {self.config['access_token']}"
        return headers

    def send_messages(
        self,
        texts: str | list[str] = None,
        img_paths: Path | list[Path] = None,
    ) -> MessengerResult:
        return self.send_to_topic(
            self.config["topic"], texts=texts, img_paths=img_paths
        )

    def send_admin_messages(self, texts: str | list[str] = None) -> MessengerResult:
        admin_topic = self.config["admin_topic"]
        if admin_topic is None:
            return MessengerResult(
                name=self.name, success=True, sent=False, detail="no admin_topic"
            )
        return self.send_to_topic(
            admin_topic, texts=texts, priority="high", tags=["warning"]
        )

    def send_to_topic(
        self,
        topic: str,
        texts: str | list[str] = None,
        img_paths: Path | list[Path] = None,
        priority: int | str = None,
        tags: list[str] = None,
    ) -> MessengerResult:
        """Send texts, then images, to one topic.
        Stops at the first failed request, so that a server that is down costs
        one timeout, not one per message."""

        topic_url = self.get_topic_url(topic)
        headers = self.build_headers(priority=priority, tags=tags)

        text_chunks = []
        for text in normalise_to_list(texts):
            text_chunks.extend(split_text_by_bytes(text, self.MAX_MESSAGE_BYTES))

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
        with requests.Session() as session:
            session.headers.update(headers)
            try:
                for text_chunk in text_chunks:
                    text_headers = (
                        {"Markdown": "yes"} if self.config["markdown"] else {}
                    )
                    response = session.post(
                        topic_url,
                        data=text_chunk.encode("utf-8"),
                        headers=text_headers,
                        timeout=self.config["timeout_seconds"],
                    )
                    response.raise_for_status()
                    n_sent = n_sent + 1

                for img_path in existing_img_paths:
                    response = session.put(
                        topic_url,
                        data=img_path.read_bytes(),
                        headers={"Filename": encode_header_value(img_path.name)},
                        timeout=self.config["timeout_seconds"],
                    )
                    response.raise_for_status()
                    n_sent = n_sent + 1
            except requests.RequestException as e:
                detail = f"{type(e).__name__} after {n_sent} sent: {e}"
                if e.response is not None:
                    detail = detail + f"\n    server says: {e.response.text.strip()}"
                logger.error(f"ntfy topic '{topic}': {detail}")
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
