from __future__ import annotations

from datetime import UTC, datetime
import logging
import sqlite3
from pathlib import Path

from data_ingestion.sftp_client import RemoteDirectory, RemoteFile


logger = logging.getLogger(__name__)


class DownloadManifest:
    """SQLite-backed record of which remote files have been downloaded."""

    def __init__(self, db_path: Path) -> None:
        """Create or open the manifest database at the given path."""
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._create_table()

    def has_completed(self, remote_file: RemoteFile) -> bool:
        """Return whether this exact remote file version completed previously."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM downloaded_files
                WHERE remote_path = ?
                  AND size = ?
                  AND modified_at = ?
                  AND status = 'completed'
                """,
                (remote_file.path, remote_file.size, remote_file.modified_at),
            ).fetchone()

        return row is not None

    def should_download(self, remote_file: RemoteFile) -> bool:
        """Return whether the remote file is new or changed and needs download."""
        return not self.has_completed(remote_file)

    def should_scan_directory(self, remote_dir: RemoteDirectory) -> bool:
        """Return whether a remote directory should be scanned for changes."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM scanned_directories
                WHERE remote_dir = ?
                  AND modified_at = ?
                  AND status = 'completed'
                """,
                (remote_dir.path, remote_dir.modified_at),
            ).fetchone()

        return row is None

    def mark_started(self, remote_file: RemoteFile) -> None:
        """Record that a download attempt has started for the remote file."""
        now = _utc_now()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO downloaded_files (
                    remote_path,
                    size,
                    modified_at,
                    local_path,
                    checksum_sha256,
                    status,
                    started_at,
                    completed_at,
                    failed_at,
                    error_message,
                    updated_at
                )
                VALUES (?, ?, ?, '', NULL, 'downloading', ?, NULL, NULL, NULL, ?)
                ON CONFLICT(remote_path) DO UPDATE SET
                    size = excluded.size,
                    modified_at = excluded.modified_at,
                    checksum_sha256 = NULL,
                    status = 'downloading',
                    started_at = excluded.started_at,
                    completed_at = NULL,
                    failed_at = NULL,
                    error_message = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    remote_file.path,
                    remote_file.size,
                    remote_file.modified_at,
                    now,
                    now,
                ),
            )
        logger.debug(
            "Download marked started remote_path=%s size=%s modified_at=%s",
            remote_file.path,
            remote_file.size,
            remote_file.modified_at,
        )

    def mark_completed(
        self,
        remote_file: RemoteFile,
        local_path: Path,
        checksum_sha256: str,
    ) -> None:
        """Record that a remote file version was downloaded successfully."""
        now = _utc_now()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO downloaded_files (
                    remote_path,
                    size,
                    modified_at,
                    local_path,
                    checksum_sha256,
                    status,
                    started_at,
                    completed_at,
                    failed_at,
                    error_message,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, 'completed', NULL, ?, NULL, NULL, ?)
                ON CONFLICT(remote_path) DO UPDATE SET
                    size = excluded.size,
                    modified_at = excluded.modified_at,
                    local_path = excluded.local_path,
                    checksum_sha256 = excluded.checksum_sha256,
                    status = 'completed',
                    completed_at = excluded.completed_at,
                    failed_at = NULL,
                    error_message = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    remote_file.path,
                    remote_file.size,
                    remote_file.modified_at,
                    str(local_path),
                    checksum_sha256,
                    now,
                    now,
                ),
            )
        logger.debug(
            "Download marked completed remote_path=%s local_path=%s checksum_sha256=%s",
            remote_file.path,
            local_path,
            checksum_sha256,
        )

    def mark_failed(self, remote_file: RemoteFile, error_message: str) -> None:
        """Record that a download attempt failed for the remote file."""
        now = _utc_now()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO downloaded_files (
                    remote_path,
                    size,
                    modified_at,
                    local_path,
                    checksum_sha256,
                    status,
                    started_at,
                    completed_at,
                    failed_at,
                    error_message,
                    updated_at
                )
                VALUES (?, ?, ?, '', NULL, 'failed', NULL, NULL, ?, ?, ?)
                ON CONFLICT(remote_path) DO UPDATE SET
                    size = excluded.size,
                    modified_at = excluded.modified_at,
                    status = 'failed',
                    failed_at = excluded.failed_at,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (
                    remote_file.path,
                    remote_file.size,
                    remote_file.modified_at,
                    now,
                    error_message,
                    now,
                ),
            )
        logger.debug(
            "Download marked failed remote_path=%s error_message=%s",
            remote_file.path,
            error_message,
        )

    def mark_directory_started(self, remote_dir: RemoteDirectory) -> None:
        """Record that a directory scan has started."""
        now = _utc_now()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO scanned_directories (
                    remote_dir,
                    modified_at,
                    status,
                    file_count,
                    started_at,
                    completed_at,
                    failed_at,
                    error_message,
                    updated_at
                )
                VALUES (?, ?, 'scanning', 0, ?, NULL, NULL, NULL, ?)
                ON CONFLICT(remote_dir) DO UPDATE SET
                    modified_at = excluded.modified_at,
                    status = 'scanning',
                    started_at = excluded.started_at,
                    completed_at = NULL,
                    failed_at = NULL,
                    error_message = NULL,
                    updated_at = excluded.updated_at
                """,
                (remote_dir.path, remote_dir.modified_at, now, now),
            )
        logger.debug(
            "Directory scan marked started remote_dir=%s modified_at=%s",
            remote_dir.path,
            remote_dir.modified_at,
        )

    def mark_directory_completed(
        self,
        remote_dir: RemoteDirectory,
        file_count: int,
    ) -> None:
        """Record that a directory scan completed successfully."""
        now = _utc_now()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO scanned_directories (
                    remote_dir,
                    modified_at,
                    status,
                    file_count,
                    started_at,
                    completed_at,
                    failed_at,
                    error_message,
                    updated_at
                )
                VALUES (?, ?, 'completed', ?, NULL, ?, NULL, NULL, ?)
                ON CONFLICT(remote_dir) DO UPDATE SET
                    modified_at = excluded.modified_at,
                    status = 'completed',
                    file_count = excluded.file_count,
                    completed_at = excluded.completed_at,
                    failed_at = NULL,
                    error_message = NULL,
                    updated_at = excluded.updated_at
                """,
                (remote_dir.path, remote_dir.modified_at, file_count, now, now),
            )
        logger.debug(
            "Directory scan marked completed remote_dir=%s modified_at=%s file_count=%s",
            remote_dir.path,
            remote_dir.modified_at,
            file_count,
        )

    def mark_directory_failed(
        self,
        remote_dir: RemoteDirectory,
        error_message: str,
    ) -> None:
        """Record that a directory scan failed."""
        now = _utc_now()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO scanned_directories (
                    remote_dir,
                    modified_at,
                    status,
                    file_count,
                    started_at,
                    completed_at,
                    failed_at,
                    error_message,
                    updated_at
                )
                VALUES (?, ?, 'failed', 0, NULL, NULL, ?, ?, ?)
                ON CONFLICT(remote_dir) DO UPDATE SET
                    modified_at = excluded.modified_at,
                    status = 'failed',
                    failed_at = excluded.failed_at,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (remote_dir.path, remote_dir.modified_at, now, error_message, now),
            )
        logger.debug(
            "Directory scan marked failed remote_dir=%s modified_at=%s error_message=%s",
            remote_dir.path,
            remote_dir.modified_at,
            error_message,
        )

    def _create_table(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS downloaded_files (
                    remote_path TEXT PRIMARY KEY,
                    size INTEGER NOT NULL,
                    modified_at INTEGER NOT NULL,
                    local_path TEXT NOT NULL DEFAULT '',
                    checksum_sha256 TEXT,
                    status TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    failed_at TEXT,
                    error_message TEXT,
                    updated_at TEXT
                )
                """
            )
            self._add_column_if_missing(connection, "checksum_sha256", "TEXT")
            self._add_column_if_missing(connection, "started_at", "TEXT")
            self._add_column_if_missing(connection, "completed_at", "TEXT")
            self._add_column_if_missing(connection, "failed_at", "TEXT")
            self._add_column_if_missing(connection, "error_message", "TEXT")
            self._add_column_if_missing(connection, "updated_at", "TEXT")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS scanned_directories (
                    remote_dir TEXT PRIMARY KEY,
                    modified_at INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    file_count INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT,
                    completed_at TEXT,
                    failed_at TEXT,
                    error_message TEXT,
                    updated_at TEXT
                )
                """
            )

    def _add_column_if_missing(
        self,
        connection: sqlite3.Connection,
        column_name: str,
        column_type: str,
    ) -> None:
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(downloaded_files)")
        }
        if column_name not in columns:
            connection.execute(
                f"ALTER TABLE downloaded_files ADD COLUMN {column_name} {column_type}"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)


def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()
