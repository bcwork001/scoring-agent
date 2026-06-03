import logging
import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from data_ingestion.download_manifest import DownloadManifest
from data_ingestion.sftp_client import SftpClient, SftpConfig
from data_ingestion.sftp_downloader import DownloadSummary, SftpDownloader


logger = logging.getLogger(__name__)


def run_ingestion() -> DownloadSummary:
    """Run SFTP ingestion using configuration from environment variables."""
    started_at = perf_counter()
    load_dotenv()
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    sftp_config = SftpConfig(
        host=_required_env("SFTP_HOST"),
        username=_required_env("SFTP_USERNAME"),
        private_key_path=Path(_required_env("PRIVATE_KEY_PATH")),
        port=int(os.environ.get("SFTP_PORT", "22")),
        passphrase=os.environ.get("SFTP_PASSPHRASE"),
        timeout_seconds=float(os.environ.get("SFTP_TIMEOUT_SECONDS", "30")),
    )

    remote_root = _required_env("SFTP_REMOTE_ROOT")
    local_root = Path(_required_env("LOCAL_ROOT"))
    manifest_path = Path(_required_env("DOWNLOAD_DEST"))
    ingestion_mode = os.environ.get("INGESTION_MODE", "fast").lower()

    logger.info(
        "Starting SFTP ingestion job mode=%s remote_root=%s local_root=%s manifest=%s",
        ingestion_mode,
        remote_root,
        local_root,
        manifest_path,
    )

    manifest = DownloadManifest(manifest_path)

    with SftpClient(sftp_config) as sftp_client:
        downloader = SftpDownloader(
            sftp_client=sftp_client,
            manifest=manifest,
            remote_root=remote_root,
            local_root=local_root,
        )

        if ingestion_mode == "fast":
            summary = downloader.run_fast_incremental()
        elif ingestion_mode == "full":
            summary = downloader.run_full_scan()
        else:
            raise RuntimeError(f"Unsupported INGESTION_MODE: {ingestion_mode}")

        elapsed_seconds = perf_counter() - started_at
        logger.info(
            "Finished SFTP ingestion job mode=%s elapsed_seconds=%.2f summary=%s",
            ingestion_mode,
            elapsed_seconds,
            summary,
        )

        return summary


def main() -> None:
    """Run SFTP ingestion as a CLI entrypoint."""
    summary = run_ingestion()
    if summary.failed_count > 0:
        logger.error(
            "SFTP ingestion job completed with failed files failed_count=%s",
            summary.failed_count,
        )
        raise SystemExit(1)


def _required_env(name: str) -> str:
    """Read a required environment variable or raise a clear error."""
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


if __name__ == "__main__":
    main()
