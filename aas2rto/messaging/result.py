from dataclasses import dataclass


@dataclass
class MessengerResult:
    """Returned by `BaseMessenger.send_messages()` and `send_admin_messages()`.

    success : nothing went wrong (nothing to send, or no admin channel, is a success)
    sent : something was actually sent
    exc : the expected exception that was caught, if success is False
    detail : human readable notes, eg. the server's response to a failed request
    """

    name: str
    success: bool
    sent: bool = False
    exc: Exception = None
    detail: str = None
