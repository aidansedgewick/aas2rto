from __future__ import annotations

import abc

from aas2rto.web.publishers.result import PublisherResult


class BasePublisher(abc.ABC):
    """
    The base class for all publishers.
    A publisher takes the static web pages in `web_base_path` and puts them somewhere
    they can be viewed (a git remote, a Vercel deployment, a remote directory...).

    __init__ is NOT abstract: subclasses currently merge and check their config
    in different ways. By convention, they are initialised with
    `(config: dict, web_base_path: Path)`.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Class attribute - the NAME of the publisher eg. 'git', 'vercel', ...
        This is also the key for this publisher's config in `web.static_pages`."""

    @abc.abstractmethod
    def publish(self) -> bool:
        """publish(self) -> bool

        Publish the current contents of `web_base_path`.
        Return True if a publish happened, and False if it was skipped (eg. because
        `publish_interval` has not elapsed).
        Expected failures should raise, to be caught in perform_all_publisher_tasks().
        """

    @abc.abstractmethod
    def perform_all_publisher_tasks(self) -> PublisherResult:
        """perform_all_publisher_tasks(self) -> PublisherResult

        The method that the StaticPagesManager will use to operate your Publisher.
        Any methods the publisher needs (outside of __init__) should be called here.

        Expected failures (eg. network errors) should be caught here and reported
        as `PublisherResult(name=self.name, success=False, exc=...)`, so that they
        do not stop the main loop. Unexpected exceptions should still propagate.

        Returns
        -------
        publisher_result : aas2rto.web.publishers.result.PublisherResult
        """
