from pathlib import Path
from dataclasses import dataclass
import hashlib
import logging

from data_ingestion.download_manifest import DownloadManifest
from data_ingestion.sftp_client import RemoteDirectory, RemoteFile, SftpClient


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DownloadSummary:
    """Counts produced by one SFTP ingestion run."""

    scanned_directory_count: int
    skipped_directory_count: int
    discovered_count: int
    skipped_count: int
    downloaded_count: int
    failed_count: int


class SftpDownloader:
    """Coordinates incremental downloads from SFTP into a local directory."""

    def __init__ (
            self,
            sftp_client: SftpClient,
            manifest: DownloadManifest,
            remote_root: str,
            local_root: Path,
    ) -> None:
        """Store the SFTP client, manifest, and source/destination roots."""
        self.sftp_client = sftp_client
        self.manifest = manifest
        self.remote_root = remote_root
        self.local_root = local_root

    def run_fast_incremental(self) -> DownloadSummary:
        """Scan only new or changed top-level directories before downloading files."""
        logger.info(
            "Starting fast incremental SFTP ingestion remote_root=%s local_root=%s",
            self.remote_root,
            self.local_root,
        )
        summary = _MutableSummary()

        for remote_dir in self.sftp_client.list_directories(self.remote_root):
            if not self.manifest.should_scan_directory(remote_dir):
                summary.skipped_directory_count += 1
                logger.debug(
                    "Skipping unchanged directory remote_dir=%s modified_at=%s",
                    remote_dir.path,
                    remote_dir.modified_at,
                )
                continue

            self._scan_directory(remote_dir, summary)

        return summary.to_download_summary()

    def run_full_scan(self) -> DownloadSummary:
        """Scan the full remote tree before downloading new or changed files."""
        logger.info(
            "Starting full SFTP ingestion scan remote_root=%s local_root=%s",
            self.remote_root,
            self.local_root,
        )
        summary = _MutableSummary()
        self._download_files_from_directory(self.remote_root, summary)
        return summary.to_download_summary()

    def _local_path_for(self, remote_file: RemoteFile) -> Path:
        """Map a remote file path to the corresponding local file path."""
        relative_path = remote_file.path.removeprefix(self.remote_root).lstrip("/")
        return self.local_root / relative_path

    def _sha256(self, path: Path) -> str:
        """Calculate the SHA-256 checksum for a local file."""
        digest = hashlib.sha256()
        
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        
        return digest.hexdigest()

    def download_new_files(self) -> DownloadSummary:
        """Download files by using the fast incremental scan mode."""
        return self.run_fast_incremental()

    def _scan_directory(
        self,
        remote_dir: RemoteDirectory,
        summary: "_MutableSummary",
    ) -> None:
        """Scan a changed top-level directory and update its checkpoint."""
        logger.info(
            "Scanning changed directory remote_dir=%s modified_at=%s",
            remote_dir.path,
            remote_dir.modified_at,
        )
        self.manifest.mark_directory_started(remote_dir)
        before = summary.discovered_count
        failed_before = summary.failed_count

        try:
            self._download_files_from_directory(remote_dir.path, summary)
            failed_delta = summary.failed_count - failed_before
            if failed_delta:
                raise RuntimeError(f"{failed_delta} files failed to download")
            self.manifest.mark_directory_completed(
                remote_dir,
                file_count=summary.discovered_count - before,
            )
            summary.scanned_directory_count += 1
            logger.info(
                "Finished scanning directory remote_dir=%s file_count=%s",
                remote_dir.path,
                summary.discovered_count - before,
            )
        except Exception as error:
            self.manifest.mark_directory_failed(remote_dir, str(error))
            logger.exception(
                "Failed to scan directory remote_dir=%s",
                remote_dir.path,
            )

    def _download_files_from_directory(
        self,
        remote_dir: str,
        summary: "_MutableSummary",
    ) -> None:
        """Download new or changed files under one remote directory."""
        for remote_file in self.sftp_client.list_files(remote_dir):
            summary.discovered_count += 1
            if not self.manifest.should_download(remote_file):
                summary.skipped_count += 1
                logger.debug(
                    "Skipping completed file remote_path=%s size=%s modified_at=%s",
                    remote_file.path,
                    remote_file.size,
                    remote_file.modified_at,
                )
                continue
            
            local_path = self._local_path_for(remote_file)
            logger.info(
                "Downloading file remote_path=%s local_path=%s size=%s modified_at=%s",
                remote_file.path,
                local_path,
                remote_file.size,
                remote_file.modified_at,
            )
            
            self.manifest.mark_started(remote_file)

            try:
                self.sftp_client.get_file(remote_file.path, local_path)
                checksum = self._sha256(local_path)
                self.manifest.mark_completed(remote_file, local_path, checksum)
                summary.downloaded_count += 1
                logger.info(
                    "Downloaded file remote_path=%s local_path=%s checksum_sha256=%s",
                    remote_file.path,
                    local_path,
                    checksum,
                )
            except Exception as error:
                self.manifest.mark_failed(remote_file, str(error))
                summary.failed_count += 1
                logger.exception(
                    "Failed to download file remote_path=%s local_path=%s",
                    remote_file.path,
                    local_path,
                )


@dataclass
class _MutableSummary:
    """Mutable counters used while an ingestion run is in progress."""

    scanned_directory_count: int = 0
    skipped_directory_count: int = 0
    discovered_count: int = 0
    skipped_count: int = 0
    downloaded_count: int = 0
    failed_count: int = 0

    def to_download_summary(self) -> DownloadSummary:
        """Convert mutable counters to the immutable public summary."""
        summary = DownloadSummary(
            scanned_directory_count=self.scanned_directory_count,
            skipped_directory_count=self.skipped_directory_count,
            discovered_count=self.discovered_count,
            skipped_count=self.skipped_count,
            downloaded_count=self.downloaded_count,
            failed_count=self.failed_count,
        )
        logger.info(
            "Download run finished scanned_directory_count=%s skipped_directory_count=%s "
            "discovered_count=%s skipped_count=%s downloaded_count=%s failed_count=%s",
            summary.scanned_directory_count,
            summary.skipped_directory_count,
            summary.discovered_count,
            summary.skipped_count,
            summary.downloaded_count,
            summary.failed_count,
        )
        return summary
