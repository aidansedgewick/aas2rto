from aas2rto.messaging.registry import (
    messenger_registry,
    MessengerRegistry,
)  # First actual module import

from aas2rto.messaging.base import BaseMessenger
from aas2rto.messaging.result import MessengerResult

# Messenger registration happens here! (none yet: Slack and Telegram are ported later)

# from aas2rto.messaging import MessagingManager

# from aas2rto.messaging.slack_messenger import SlackMessenger
# from aas2rto.messaging.telegram_messenger import TelegramMessenger
# from aas2rto.messaging.git_webpage_manager import GitWebpageManager
