from __future__ import annotations

import copy
from pathlib import Path

import pytest

import numpy as np

from astropy.time import Time

from aas2rto.messaging.base import BaseMessenger
from aas2rto.messaging.messaging_manager import MessagingManager, DefaultMessageFilter
from aas2rto.messaging.ntfy_messenger import NtfyMessenger
from aas2rto.messaging.result import MessengerResult
from aas2rto.messaging.telegram_messenger import TelegramMessenger
from aas2rto.messaging.slack_messenger import SlackMessenger
from aas2rto.path_manager import PathManager
from aas2rto.target import Target
from aas2rto.target_lookup import TargetLookup


class RecordingMessenger(BaseMessenger):
    """A BaseMessenger that records what it is asked to send."""

    name = "recording"

    def __init__(self, success: bool = True, exception_to_raise: Exception = None):
        self.success = success
        self.exception_to_raise = exception_to_raise
        self.sent_messages: list[dict] = []
        self.sent_admin_messages: list = []

    def format_link(self, link: str, text: str = "", prefix: str = "https://") -> str:
        return f"<recording-link {prefix}{link}>"

    def send_messages(
        self, texts: str | list[str] = None, img_paths: Path | list[Path] = None
    ) -> MessengerResult:
        if self.exception_to_raise is not None:
            raise self.exception_to_raise
        self.sent_messages.append(dict(texts=texts, img_paths=img_paths))
        return MessengerResult(name=self.name, success=self.success, sent=self.success)

    def send_admin_messages(self, texts: str | list[str] = None) -> MessengerResult:
        if self.exception_to_raise is not None:
            raise self.exception_to_raise
        self.sent_admin_messages.append(texts)
        return MessengerResult(name=self.name, success=True, sent=True)


@pytest.fixture
def msg_filter():
    return DefaultMessageFilter()


@pytest.fixture
def recording_messenger() -> RecordingMessenger:
    return RecordingMessenger()


def set_up_messageable_target(msg_mgr: MessagingManager, t_fixed: Time) -> Target:
    T00 = msg_mgr.target_lookup["T00"]
    T00.update_science_score_history(1.0, t_fixed)
    T00.updated = True
    T00.info_messages.append("here's a message!")
    return T00


class Test__DefaultMessageFilter:
    def test__init(self):
        # Act
        f = DefaultMessageFilter()

    def test__allow(
        self, basic_target: Target, msg_filter: DefaultMessageFilter, t_fixed: Time
    ):
        # Arrange
        basic_target.updated = True
        basic_target.info_messages.append("Some information")
        basic_target.update_science_score_history(1.0, t_ref=t_fixed)

        # Act
        allow, reasons = msg_filter(basic_target, t_ref=t_fixed)

        # Assert
        assert allow
        assert set(reasons) == set()

    def test__nothing(
        self, basic_target: Target, msg_filter: DefaultMessageFilter, t_fixed: Time
    ):
        # Act
        allow, reasons = msg_filter(basic_target, t_ref=t_fixed)

        # Assert
        assert not allow
        assert set(reasons) == set(["no science score", "no messages", "not updated"])

    def test__no_score(
        self, basic_target: Target, msg_filter: DefaultMessageFilter, t_fixed: Time
    ):
        # Arrange
        basic_target.updated = True
        basic_target.info_messages.append("Some information")

        # Act
        allow, reasons = msg_filter(basic_target, t_ref=t_fixed)

        # Assert
        assert not allow
        assert set(reasons) == set(["no science score"])

    def test__low_score(
        self, basic_target: Target, msg_filter: DefaultMessageFilter, t_fixed: Time
    ):
        # Arrange
        basic_target.updated = True
        basic_target.info_messages.append("Some information")
        basic_target.update_science_score_history(-1.0, t_ref=t_fixed)

        # Act
        allow, reasons = msg_filter(basic_target, t_ref=t_fixed)

        # Assert
        assert not allow
        assert set(reasons) == set(["low score"])

    def test__no_recent_sent(
        self, basic_target: Target, msg_filter: DefaultMessageFilter, t_fixed: Time
    ):
        # Arrange
        basic_target.updated = True
        basic_target.info_messages.append("Some information")
        basic_target.update_science_score_history(1.0, t_ref=t_fixed)
        first_allow, reasons = msg_filter(basic_target, t_ref=t_fixed)
        assert first_allow  # reminder
        basic_target.last_message_time = t_fixed

        # Act
        allow, reasons = msg_filter(basic_target, t_ref=t_fixed)

        # Assert
        assert not allow
        assert set(reasons) == set(["recent message"])


class Test__MsgMgrInit:
    def test__normal_init(
        self, msg_mgr_config: dict, tlookup: TargetLookup, path_mgr: PathManager
    ):
        # Act
        mgr = MessagingManager(msg_mgr_config, tlookup, path_mgr)

        # Assert
        assert isinstance(mgr.messengers["telegram"], TelegramMessenger)
        assert isinstance(mgr.messengers["slack"], SlackMessenger)

    def test__no_use_respected(
        self, msg_mgr_config: dict, tlookup: TargetLookup, path_mgr: PathManager
    ):
        # Arrange
        msg_mgr_config["telegram"]["use"] = False
        msg_mgr_config["slack"]["use"] = False

        # Act
        mgr = MessagingManager(msg_mgr_config, tlookup, path_mgr)

        # Assert
        assert "telegram" not in mgr.messengers
        assert "slack" not in mgr.messengers

    def test__user_config_not_modified(
        self, msg_mgr_config: dict, tlookup: TargetLookup, path_mgr: PathManager
    ):
        # Arrange
        msg_mgr_config["slack"]["use"] = False
        config_before = copy.deepcopy(msg_mgr_config)

        # Act
        MessagingManager(msg_mgr_config, tlookup, path_mgr)

        # Assert
        assert msg_mgr_config == config_before

    def test__unknown_mgr_raises(
        self, msg_mgr_config: dict, tlookup: TargetLookup, path_mgr: PathManager
    ):
        # Arrange
        msg_mgr_config["other_msgr"] = {"use": True, "token": "xyz", "aaagh": 10}

        # Act
        with pytest.raises(NotImplementedError):
            mgr = MessagingManager(msg_mgr_config, tlookup, path_mgr)

    def test__registered_messenger_init(
        self, msg_mgr_config: dict, tlookup: TargetLookup, path_mgr: PathManager
    ):
        # Arrange
        msg_mgr_config["ntfy"] = {"topic": "aas2rto_test"}

        # Act
        mgr = MessagingManager(msg_mgr_config, tlookup, path_mgr)

        # Assert
        assert isinstance(mgr.messengers["ntfy"], NtfyMessenger)
        assert set(mgr.messengers.keys()) == set(["ntfy", "slack", "telegram"])


class Test__AdminMessages:
    def test__message_admins(self, msg_mgr: MessagingManager):
        # Act
        results = msg_mgr.send_admin_messages(texts="some message")

        # Assert
        results_by_name = {result.name: result for result in results}
        assert set(results_by_name.keys()) == set(["slack", "telegram"])
        assert results_by_name["telegram"].success
        assert results_by_name["telegram"].sent
        assert not results_by_name["slack"].sent  # no admin channel

    def test__no_tele_msgr(self, msg_mgr: MessagingManager):
        # Arrange
        msg_mgr.messengers.pop("telegram")

        # Act
        results = msg_mgr.send_admin_messages(texts="blah")

        # Assert
        assert [result.name for result in results] == ["slack"]
        assert not results[0].sent


class Test__BaseMessengerAdminMessages:
    def test__admin_messages_sent(
        self, msg_mgr: MessagingManager, recording_messenger: RecordingMessenger
    ):
        # Arrange
        msg_mgr.messengers["recording"] = recording_messenger

        # Act
        msg_mgr.send_admin_messages(texts="some message")

        # Assert
        assert recording_messenger.sent_admin_messages == ["some message"]

    def test__admin_messages_raising_messenger(self, msg_mgr: MessagingManager):
        # Arrange
        msg_mgr.messengers["recording"] = RecordingMessenger(
            exception_to_raise=ValueError("broken")
        )

        # Act
        results = msg_mgr.send_admin_messages(texts="blah")

        # Assert
        recording_results = [r for r in results if r.name == "recording"]
        assert len(recording_results) == 1
        assert not recording_results[0].success
        assert isinstance(recording_results[0].exc, ValueError)

    def test__crash_reports_joined(
        self, msg_mgr: MessagingManager, recording_messenger: RecordingMessenger
    ):
        # Arrange
        msg_mgr.messengers["recording"] = recording_messenger

        # Act
        msg_mgr.send_crash_reports(text="report: crash in program...")

        # Assert
        assert len(recording_messenger.sent_admin_messages) == 1
        sent_text = recording_messenger.sent_admin_messages[0]
        assert isinstance(sent_text, str)
        assert sent_text.startswith("report: crash in program...")


class Test__BaseMessengerTasks:
    def test__messages_sent(
        self,
        msg_mgr: MessagingManager,
        recording_messenger: RecordingMessenger,
        t_fixed: Time,
    ):
        # Arrange
        msg_mgr.messengers["recording"] = recording_messenger
        T00 = set_up_messageable_target(msg_mgr, t_fixed)
        T00.alt_ids["tns"] = "2026abc"

        # Act
        results, reasons = msg_mgr.perform_messaging_tasks(t_ref=t_fixed)

        # Assert
        assert len(recording_messenger.sent_messages) == 1
        sent_texts = recording_messenger.sent_messages[0]["texts"]
        assert "here's a message!" in sent_texts
        assert "<recording-link" in sent_texts  # used messenger.format_link
        assert isinstance(T00.last_message_time, Time)

    def test__text_escaped_but_not_links(
        self,
        msg_mgr: MessagingManager,
        t_fixed: Time,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Arrange
        sent_texts = []
        telegram_msgr = msg_mgr.messengers["telegram"]
        original_send_messages = telegram_msgr.send_messages

        def record_send_messages(texts=None, img_paths=None):
            sent_texts.append(texts)
            return original_send_messages(texts=texts, img_paths=img_paths)

        monkeypatch.setattr(telegram_msgr, "send_messages", record_send_messages)
        T00 = set_up_messageable_target(msg_mgr, t_fixed)
        T00.alt_ids["tns"] = "2026abc"
        T00.flags["peak_dt"] = "<n/a>"
        T00.info_messages.append("mag < 18")

        # Act
        msg_mgr.perform_messaging_tasks(t_ref=t_fixed)

        # Assert
        assert "peak dt: &lt;n/a&gt;" in sent_texts[0]
        assert "mag &lt; 18" in sent_texts[0]
        assert "<a href='https://wis-tns.org/object/2026abc'>" in sent_texts[0]

    def test__failed_result(self, msg_mgr: MessagingManager, t_fixed: Time):
        # Arrange
        msg_mgr.messengers["recording"] = RecordingMessenger(success=False)
        T00 = set_up_messageable_target(msg_mgr, t_fixed)

        # Act
        results, reasons = msg_mgr.perform_messaging_tasks(t_ref=t_fixed)

        # Assert
        assert T00.last_message_time is None
        assert "T00" in results["error"]
        assert "T00" in reasons["recording_failed"]

    def test__raising_messenger(self, msg_mgr: MessagingManager, t_fixed: Time):
        # Arrange
        msg_mgr.messengers["recording"] = RecordingMessenger(
            exception_to_raise=ValueError("broken")
        )
        T00 = set_up_messageable_target(msg_mgr, t_fixed)

        # Act
        results, reasons = msg_mgr.perform_messaging_tasks(t_ref=t_fixed)

        # Assert
        assert T00.last_message_time is None
        assert "T00" in reasons["recording_failed"]


class Test__MessagingTasks:
    def test__updated_and_scored(self, msg_mgr: MessagingManager, t_fixed: Time):
        # Arrange
        T00 = msg_mgr.target_lookup["T00"]
        T00.update_science_score_history(1.0, t_fixed)
        T00.updated = True
        T00.info_messages.append("here's a message!")
        assert T00.last_message_time is None  # reminder...

        # Act
        results, reasons = msg_mgr.perform_messaging_tasks(t_ref=t_fixed)

        # Assert
        assert set(results["sent"]) == set(["T00"])
        assert set(results["skipped"]) == set(["T01"])

        assert isinstance(T00.last_message_time, Time)
        assert np.isclose(T00.last_message_time.mjd - 60000.0, 0.0)

        assert "T01" in reasons["not updated"]
        assert "T01" in reasons["no messages"]
        assert "T01" in reasons["no science score"]

    def test__no_update_msgs(self, msg_mgr: MessagingManager, t_fixed: Time):
        # Arrange
        msg_mgr.target_lookup["T00"].update_science_score_history(1.0, t_fixed)
        msg_mgr.target_lookup["T00"].updated = True
        # DON'T attach update messages

        # Act
        results, reasons = msg_mgr.perform_messaging_tasks(t_ref=t_fixed)

        # Assert
        assert set(results.keys()) == set(["sent", "skipped", "error"])
        assert set(results["sent"]) == set()
        assert set(results["skipped"]) == set(["T00", "T01"])

        # check filter 'reason' names on fail
        assert "T00" in reasons["no messages"]
        assert "T01" in reasons["not updated"]

    def test__no_score(self, msg_mgr: MessagingManager, t_fixed: Time):
        # Arrange
        # DON'T update score.
        msg_mgr.target_lookup["T00"].updated = True
        msg_mgr.target_lookup["T00"].info_messages.append("here's a message!")

        # Act
        results, reasons = msg_mgr.perform_messaging_tasks(t_ref=t_fixed)

        # Assert
        assert set(results.keys()) == set(["sent", "skipped", "error"])
        assert set(results["sent"]) == set()
        assert set(results["skipped"]) == set(["T00", "T01"])

    def test__bad_score(self, msg_mgr: MessagingManager, t_fixed: Time):
        # Arrange
        msg_mgr.target_lookup["T00"].update_science_score_history(-1.0, t_fixed)
        msg_mgr.target_lookup["T00"].updated = True
        msg_mgr.target_lookup["T00"].info_messages.append("here's a message!")

        # Act
        results, reasons = msg_mgr.perform_messaging_tasks(t_ref=t_fixed)

        # Assert
        assert set(results.keys()) == set(["sent", "skipped", "error"])
        assert set(results["sent"]) == set()
        assert set(results["skipped"]) == set(["T00", "T01"])


class Test__CrashReports:
    def test__crash_reports(self, msg_mgr: MessagingManager, t_fixed: Time):
        # Act
        results = msg_mgr.send_crash_reports(text="report: crash in program...")

        # Assert
        results_by_name = {result.name: result for result in results}
        assert results_by_name["telegram"].success
        assert results_by_name["telegram"].sent

    def test__no_msgr(self, msg_mgr: MessagingManager, t_fixed: Time):
        # Arrange
        msg_mgr.messengers = {}

        # Act
        results = msg_mgr.send_crash_reports(text="some unsent report...")

        # Assert
        assert results == []
