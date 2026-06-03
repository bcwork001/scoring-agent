from pathlib import Path

from data_ingestion import main as ingestion_main
from data_ingestion.sftp_client import RemoteDirectory, RemoteFile
from data_ingestion.sftp_downloader import DownloadSummary, SftpDownloader


def _set_required_ingestion_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SFTP_HOST", "example.test")
    monkeypatch.setenv("SFTP_USERNAME", "user")
    monkeypatch.setenv("PRIVATE_KEY_PATH", str(tmp_path / "key"))
    monkeypatch.setenv("SFTP_REMOTE_ROOT", "/data")
    monkeypatch.setenv("LOCAL_ROOT", str(tmp_path / "raw"))
    monkeypatch.setenv("DOWNLOAD_DEST", str(tmp_path / "state" / "manifest.sqlite3"))


def test_run_ingestion_returns_download_summary(monkeypatch, tmp_path):
    _set_required_ingestion_env(monkeypatch, tmp_path)
    expected = DownloadSummary(
        scanned_directory_count=1,
        skipped_directory_count=0,
        discovered_count=3,
        skipped_count=1,
        downloaded_count=2,
        failed_count=0,
    )

    class FakeSftpClient:
        def __init__(self, config):
            self.config = config

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

    class FakeDownloader:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def run_fast_incremental(self):
            return expected

    monkeypatch.setattr(ingestion_main, "SftpClient", FakeSftpClient)
    monkeypatch.setattr(ingestion_main, "DownloadManifest", lambda path: object())
    monkeypatch.setattr(ingestion_main, "SftpDownloader", FakeDownloader)

    assert ingestion_main.run_ingestion() == expected


def test_failed_file_prevents_directory_from_being_marked_completed(tmp_path):
    events = []

    class FakeClient:
        def list_directories(self, remote_root):
            assert remote_root == "/data"
            yield RemoteDirectory(path="/data/agent-a", modified_at=123)

        def list_files(self, remote_dir):
            assert remote_dir == "/data/agent-a"
            yield RemoteFile(path="/data/agent-a/output.json", size=10, modified_at=456)

        def get_file(self, remote_path, local_path):
            raise OSError("download failed")

    class FakeManifest:
        def should_scan_directory(self, remote_dir):
            return True

        def mark_directory_started(self, remote_dir):
            events.append("directory_started")

        def mark_directory_completed(self, remote_dir, file_count):
            events.append("directory_completed")

        def mark_directory_failed(self, remote_dir, error_message):
            events.append("directory_failed")

        def should_download(self, remote_file):
            return True

        def mark_started(self, remote_file):
            events.append("file_started")

        def mark_completed(self, remote_file, local_path, checksum_sha256):
            events.append("file_completed")

        def mark_failed(self, remote_file, error_message):
            events.append("file_failed")

    downloader = SftpDownloader(
        sftp_client=FakeClient(),
        manifest=FakeManifest(),
        remote_root="/data",
        local_root=tmp_path,
    )

    summary = downloader.run_fast_incremental()

    assert summary.failed_count == 1
    assert "directory_failed" in events
    assert "directory_completed" not in events
