from __future__ import annotations

import pytest
from pathlib import Path

import requests

from aas2rto.exc import (
    ConfigError,
    MissingRequiredConfigKeyError,
    UnexpectedKeysWarning,
)
from aas2rto.messaging.base import BaseMessenger
from aas2rto.messaging.ntfy_messenger import NtfyMessenger, split_text_by_bytes
from aas2rto.messaging.registry import messenger_registry
from aas2rto.messaging.result import MessengerResult


class FakeRequestsResponse:
    def __init__(self, status_code: int = 200, text: str = "{}"):
        self.status_code = status_code
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error", response=self)


class FakeRequestsSession:
    """Stands in for `requests.Session`, and records every request in `calls`.
    Set `responses` to a list of FakeRequestsResponse or Exception to return/raise
    in order (default: FakeRequestsResponse() with status 200)."""

    def __init__(self):
        self.headers: dict[str, str] = {}
        self.calls: list[dict] = []
        self.responses: list[FakeRequestsResponse | Exception] = []

    def __enter__(self) -> FakeRequestsSession:
        self.headers = {}  # Each `with requests.Session()` starts with no headers.
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def _request(
        self,
        method: str,
        url: str,
        data: bytes = None,
        headers: dict[str, str] = None,
        timeout: float = None,
    ) -> FakeRequestsResponse:
        call = dict(
            method=method,
            url=url,
            data=data,
            headers={**self.headers, **(headers or {})},
            timeout=timeout,
        )
        self.calls.append(call)
        response = self.responses.pop(0) if self.responses else FakeRequestsResponse()
        if isinstance(response, Exception):
            raise response
        return response

    def post(self, url: str, **kwargs) -> FakeRequestsResponse:
        return self._request("POST", url, **kwargs)

    def put(self, url: str, **kwargs) -> FakeRequestsResponse:
        return self._request("PUT", url, **kwargs)


@pytest.fixture
def fake_requests_session(monkeypatch: pytest.MonkeyPatch) -> FakeRequestsSession:
    session = FakeRequestsSession()

    # NtfyMessenger calls `requests.Session()` to make a new session, so the patch
    # must be callable: patching with `session` itself would call the instance.
    def create_fake_requests_session() -> FakeRequestsSession:
        return session

    monkeypatch.setattr(
        "aas2rto.messaging.ntfy_messenger.requests.Session",
        create_fake_requests_session,
    )
    return session


@pytest.fixture
def ntfy_config() -> dict:
    return {"topic": "aas2rto_test", "admin_topic": "aas2rto_admin"}


@pytest.fixture
def ntfy_msgr(ntfy_config: dict) -> NtfyMessenger:
    return NtfyMessenger(ntfy_config)


@pytest.fixture
def img_path(tmp_path: Path) -> Path:
    path = tmp_path / "lc.png"
    path.write_bytes(b"\x89PNG fake image")
    return path


class Test__NtfyMsgrInit:
    def test__init(self, ntfy_config: dict):
        # Act
        msgr = NtfyMessenger(ntfy_config)

        # Assert
        assert isinstance(msgr, BaseMessenger)
        assert msgr.get_topic_url("aas2rto_test") == "https://ntfy.sh/aas2rto_test"

    def test__registered(self):
        # Assert
        assert messenger_registry.get("ntfy") is NtfyMessenger

    def test__missing_topic_raises(self, ntfy_config: dict):
        # Arrange
        ntfy_config.pop("topic")

        # Act
        with pytest.raises(MissingRequiredConfigKeyError):
            NtfyMessenger(ntfy_config)

    def test__unexpected_key_warns(self, ntfy_config: dict):
        # Arrange
        ntfy_config["acess_token"] = "tk_abc"

        # Act
        with pytest.warns(UnexpectedKeysWarning):
            NtfyMessenger(ntfy_config)

    def test__bad_priority_raises(self, ntfy_config: dict):
        # Arrange
        ntfy_config["priority"] = 7

        # Act
        with pytest.raises(ConfigError):
            NtfyMessenger(ntfy_config)

    def test__trailing_slash_removed(self, ntfy_config: dict):
        # Arrange
        ntfy_config["server_url"] = "https://ntfy.example.org/"

        # Act
        msgr = NtfyMessenger(ntfy_config)

        # Assert
        assert msgr.get_topic_url("t") == "https://ntfy.example.org/t"

    def test__default_tags_not_shared(self, ntfy_config: dict):
        # Act
        msgr = NtfyMessenger(ntfy_config)
        msgr.config["tags"].append("telescope")

        # Assert
        assert NtfyMessenger.default_config["tags"] == []


class Test__FormatLink:
    def test__plain(self, ntfy_msgr: NtfyMessenger):
        # Act
        formatted = ntfy_msgr.format_link("wis-tns.org/object/2026abc", text="TNS")

        # Assert
        assert formatted == "https://wis-tns.org/object/2026abc"

    def test__markdown(self, ntfy_config: dict):
        # Arrange
        ntfy_config["markdown"] = True
        msgr = NtfyMessenger(ntfy_config)

        # Act
        formatted = msgr.format_link("wis-tns.org/object/2026abc", text="TNS")

        # Assert
        assert formatted == "[TNS](https://wis-tns.org/object/2026abc)"


class Test__SplitText:
    def test__short_text_unchanged(self):
        assert split_text_by_bytes("line1\nline2", 100) == ["line1\nline2"]

    def test__split_at_lines(self):
        # Act
        chunks = split_text_by_bytes("aaaa\nbbbb\ncccc", 10)

        # Assert
        assert chunks == ["aaaa\nbbbb", "cccc"]

    def test__long_line_split(self):
        # Act
        chunks = split_text_by_bytes("a" * 25, 10)

        # Assert
        assert chunks == ["a" * 10, "a" * 10, "a" * 5]

    def test__multibyte_not_split_mid_character(self):
        # Act
        chunks = split_text_by_bytes("α" * 7, 5)  # 2 bytes each

        # Assert
        assert all(len(chunk.encode("utf-8")) <= 5 for chunk in chunks)
        assert "".join(chunks) == "α" * 7


class Test__SendMessages:
    def test__send_text(
        self, ntfy_msgr: NtfyMessenger, fake_requests_session: FakeRequestsSession
    ):
        # Act
        result = ntfy_msgr.send_messages(texts="some message")

        # Assert
        assert result == MessengerResult(name="ntfy", success=True, sent=True)
        assert len(fake_requests_session.calls) == 1
        call = fake_requests_session.calls[0]
        assert call["method"] == "POST"
        assert call["url"] == "https://ntfy.sh/aas2rto_test"
        assert call["data"] == b"some message"
        assert call["headers"]["Priority"] == "3"
        assert "Authorization" not in call["headers"]
        assert call["timeout"] == 10.0

    def test__send_image(
        self,
        ntfy_msgr: NtfyMessenger,
        fake_requests_session: FakeRequestsSession,
        img_path: Path,
    ):
        # Act
        result = ntfy_msgr.send_messages(texts=["t1", "t2"], img_paths=img_path)

        # Assert
        assert result.success and result.sent
        assert [c["method"] for c in fake_requests_session.calls] == [
            "POST",
            "POST",
            "PUT",
        ]
        assert fake_requests_session.calls[2]["headers"]["Filename"] == "lc.png"
        assert fake_requests_session.calls[2]["data"] == img_path.read_bytes()

    def test__nothing_to_send(
        self, ntfy_msgr: NtfyMessenger, fake_requests_session: FakeRequestsSession
    ):
        # Act
        result = ntfy_msgr.send_messages()

        # Assert
        assert result.success and not result.sent
        assert fake_requests_session.calls == []

    def test__missing_image_is_not_failure(
        self,
        ntfy_msgr: NtfyMessenger,
        fake_requests_session: FakeRequestsSession,
        tmp_path: Path,
    ):
        # Act
        result = ntfy_msgr.send_messages(texts="t", img_paths=tmp_path / "missing.png")

        # Assert
        assert result.success
        assert "missing.png" in result.detail
        assert len(fake_requests_session.calls) == 1

    def test__long_text_chunked(
        self, ntfy_msgr: NtfyMessenger, fake_requests_session: FakeRequestsSession
    ):
        # Arrange
        text = "\n".join(f"line {ii:05d}" for ii in range(1000))  # ~11 kB

        # Act
        ntfy_msgr.send_messages(texts=text)

        # Assert
        assert len(fake_requests_session.calls) == 3
        assert all(len(c["data"]) <= 4096 for c in fake_requests_session.calls)

    def test__token_title_markdown_headers(
        self, ntfy_config: dict, fake_requests_session: FakeRequestsSession
    ):
        # Arrange
        ntfy_config.update(
            access_token="tk_abc", title="aas2rto α", markdown=True, tags=["telescope"]
        )
        msgr = NtfyMessenger(ntfy_config)

        # Act
        msgr.send_messages(texts="t")

        # Assert
        headers = fake_requests_session.calls[0]["headers"]
        assert headers["Authorization"] == "Bearer tk_abc"
        assert headers["Title"].startswith("=?utf-8?")  # RFC 2047
        assert headers["Markdown"] == "yes"
        assert headers["Tags"] == "telescope"


class Test__SendFailures:
    def test__http_error_returned(
        self, ntfy_msgr: NtfyMessenger, fake_requests_session: FakeRequestsSession
    ):
        # Arrange
        fake_requests_session.responses = [
            FakeRequestsResponse(403, '{"error":"forbidden"}')
        ]

        # Act
        result = ntfy_msgr.send_messages(texts="t")

        # Assert
        assert not result.success
        assert not result.sent
        assert isinstance(result.exc, requests.HTTPError)
        assert "forbidden" in result.detail

    def test__stops_after_first_failure(
        self, ntfy_msgr: NtfyMessenger, fake_requests_session: FakeRequestsSession
    ):
        # Arrange
        fake_requests_session.responses = [
            FakeRequestsResponse(),
            requests.ConnectionError("down"),
        ]

        # Act
        result = ntfy_msgr.send_messages(texts=["t1", "t2", "t3"])

        # Assert
        assert not result.success
        assert result.sent  # t1 went out
        assert len(fake_requests_session.calls) == 2

    def test__timeout_returned(
        self, ntfy_msgr: NtfyMessenger, fake_requests_session: FakeRequestsSession
    ):
        # Arrange
        fake_requests_session.responses = [requests.Timeout("slow")]

        # Act
        result = ntfy_msgr.send_messages(texts="t")

        # Assert
        assert not result.success
        assert isinstance(result.exc, requests.Timeout)


class Test__SendAdminMessages:
    def test__admin_topic(
        self, ntfy_msgr: NtfyMessenger, fake_requests_session: FakeRequestsSession
    ):
        # Act
        result = ntfy_msgr.send_admin_messages(texts="crash")

        # Assert
        assert result.success
        call = fake_requests_session.calls[0]
        assert call["url"] == "https://ntfy.sh/aas2rto_admin"
        assert call["headers"]["Priority"] == "high"
        assert call["headers"]["Tags"] == "warning"

    def test__no_admin_topic(
        self, ntfy_config: dict, fake_requests_session: FakeRequestsSession
    ):
        # Arrange
        ntfy_config.pop("admin_topic")
        msgr = NtfyMessenger(ntfy_config)

        # Act
        result = msgr.send_admin_messages(texts="crash")

        # Assert
        assert result.success and not result.sent
        assert fake_requests_session.calls == []
