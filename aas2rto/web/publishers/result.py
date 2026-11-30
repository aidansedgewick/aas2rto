from dataclasses import dataclass


@dataclass
class PublisherResult:
    """Returned by `BasePublisher.perform_all_publisher_tasks()`.

    success : nothing went wrong (a skip due to `publish_interval` is a success)
    published : something was actually pushed
        (or committed, for a GitPublisher with use_remote=False)
    exc : the expected exception that was caught, if success is False
    detail : human readable notes, eg. reason for skipping
    """

    name: str
    success: bool
    published: bool = False
    exc: Exception = None
    detail: str = None
