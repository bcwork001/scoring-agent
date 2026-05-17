from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator
import logging
import posixpath
import stat
import paramiko

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SftpConfig:
    """Connection settings required to authenticate to the SFTP server."""

    host: str
    username: str
    private_key_path: Path
    port: int = 22
    passphrase: str | None = None
    timeout_seconds: float = 30

@dataclass(frozen=True)
class RemoteFile:
    """Metadata for a regular file discovered on the remote SFTP server."""

    path: str
    size: int
    modified_at: int


@dataclass(frozen=True)
class RemoteDirectory:
    """Metadata for a directory discovered on the remote SFTP server."""

    path: str
    modified_at: int


class SftpClient:
    """Small SFTP adapter for listing remote files and fetching individual files."""

    def __init__(self, config: SftpConfig) -> None:
        """Store connection settings without opening the network connection yet."""
        self.config = config
        self._ssh: paramiko.SSHClient | None = None
        self._sftp: paramiko.SFTPClient | None = None

    def __enter__(self) -> "SftpClient":
        """Open the SSH and SFTP sessions for use inside a context manager."""
        if not self.config.private_key_path.is_file():
            raise FileNotFoundError(
                f"Private key path must be a file: {self.config.private_key_path}"
            )

        logger.info(
            "Opening SFTP connection host=%s port=%s username=%s",
            self.config.host,
            self.config.port,
            self.config.username,
        )
        ssh = paramiko.SSHClient()
        ssh.load_system_host_keys()
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        ssh.connect(
            hostname=self.config.host,
            port=self.config.port,
            username=self.config.username,
            key_filename=str(self.config.private_key_path),
            passphrase=self.config.passphrase,
            timeout=self.config.timeout_seconds,
            banner_timeout=self.config.timeout_seconds,
            auth_timeout=self.config.timeout_seconds,
            look_for_keys=False,
            allow_agent=False,
        )
        self._ssh = ssh
        self._sftp = ssh.open_sftp()
        logger.info("SFTP connection opened host=%s", self.config.host)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the SFTP and SSH sessions when leaving the context manager."""
        if self._sftp is not None:
            self._sftp.close()
        if self._ssh is not None:
            self._ssh.close()
        logger.info("SFTP connection closed host=%s", self.config.host)

    def list_files(self, remote_dir: str) -> Iterator[RemoteFile]:
        """Yield all regular files under a remote directory recursively."""
        sftp = self._require_sftp()
        logger.info("Listing remote files recursively remote_dir=%s", remote_dir)
        yield from self._walk_files(sftp, remote_dir)

    def list_directories(self, remote_dir: str) -> Iterator[RemoteDirectory]:
        """Yield direct child directories under a remote directory."""
        sftp = self._require_sftp()
        logger.info("Listing child directories remote_dir=%s", remote_dir)

        try:
            entries = sftp.listdir_attr(remote_dir)
        except PermissionError:
            logger.warning(
                "Skipping remote directory because permission was denied remote_dir=%s",
                remote_dir,
            )
            return

        directory_count = 0
        for entry in entries:
            mode = entry.st_mode or 0
            if stat.S_ISDIR(mode):
                directory_count += 1
                yield RemoteDirectory(
                    path=posixpath.join(remote_dir, entry.filename),
                    modified_at=entry.st_mtime or 0,
                )
        logger.info(
            "Finished listing child directories remote_dir=%s directory_count=%s",
            remote_dir,
            directory_count,
        )

    def get_file(self, remote_path: str, local_path: Path) -> None:
        """Fetch one remote SFTP file and write it to a local path atomically."""
        sftp = self._require_sftp()
        local_path.parent.mkdir(parents=True, exist_ok=True)

        logger.debug(
            "Fetching SFTP file remote_path=%s local_path=%s",
            remote_path,
            local_path,
        )
        tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
        sftp.get(remote_path, str(tmp_path))
        tmp_path.replace(local_path)
        logger.debug(
            "Fetched SFTP file remote_path=%s local_path=%s",
            remote_path,
            local_path,
        )

    def _require_sftp(self) -> paramiko.SFTPClient:
        if self._sftp is None:
            raise RuntimeError("SftpClient is not connected. Use 'with SftpClient(...)'.")
        return self._sftp

    def _walk_files(
        self,
        sftp: paramiko.SFTPClient,
        remote_dir: str,
    ) -> Iterator[RemoteFile]:
        try:
            logger.debug("Listing remote directory entries remote_dir=%s", remote_dir)
            entries = sftp.listdir_attr(remote_dir)
        except PermissionError:
            logger.warning(
                "Skipping remote directory because permission was denied remote_dir=%s",
                remote_dir,
            )
            return
        logger.debug(
            "Listed remote directory entries remote_dir=%s entry_count=%s",
            remote_dir,
            len(entries),
        )

        for entry in entries:
            remote_path = posixpath.join(remote_dir, entry.filename)
            mode = entry.st_mode or 0

            if stat.S_ISDIR(mode):
                yield from self._walk_files(sftp, remote_path)
                continue

            if stat.S_ISREG(mode):
                yield RemoteFile(
                    path=remote_path,
                    size=entry.st_size or 0,
                    modified_at=entry.st_mtime or 0,
                )
