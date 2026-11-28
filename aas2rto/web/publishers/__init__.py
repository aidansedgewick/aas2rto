from aas2rto.web.publishers.registry import (
    publisher_registry,
    PublisherRegistry,
)  # First actual module import

from aas2rto.web.publishers.base import BasePublisher
from aas2rto.web.publishers.base_ssh_publisher import BaseSshPublisher
from aas2rto.web.publishers.result import PublisherResult

# Publisher registration happens here!
from aas2rto.web.publishers.git_publisher import GitPublisher
from aas2rto.web.publishers.vercel_publisher import VercelPublisher
from aas2rto.web.publishers.rsync_publisher import RsyncPublisher
from aas2rto.web.publishers.sshfs_rsync_publisher import SshfsRsyncPublisher
from aas2rto.web.publishers.sftp_publisher import SftpPublisher
