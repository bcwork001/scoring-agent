from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import stat

from dotenv import load_dotenv

from data_ingestion.sftp_client import SftpClient, SftpConfig


def main() -> None:
    """Print one-level SFTP metadata for checking remote timestamps."""
    load_dotenv()

    remote_dir = os.environ.get("SFTP_REMOTE_ROOT", "/data")
    limit = int(os.environ.get("PROBE_LIMIT", "50"))

    config = SftpConfig(
        host=_required_env("SFTP_HOST"),
        username=_required_env("SFTP_USERNAME"),
        private_key_path=Path(_required_env("PRIVATE_KEY_PATH")),
        port=int(os.environ.get("SFTP_PORT", "22")),
        passphrase=os.environ.get("SFTP_PASSPHRASE"),
        timeout_seconds=float(os.environ.get("SFTP_TIMEOUT_SECONDS", "30")),
    )

    with SftpClient(config) as client:
        sftp = client._require_sftp()
        entries = sftp.listdir_attr(remote_dir)

    print(f"remote_dir={remote_dir}")
    print(f"entries={len(entries)}")
    print("kind\tmtime_raw\tmtime_local\tsize\tname")

    for entry in entries[:limit]:
        mode = entry.st_mode or 0
        kind = _kind(mode)
        mtime = entry.st_mtime or 0
        mtime_text = datetime.fromtimestamp(mtime).isoformat() if mtime else ""
        size = entry.st_size or 0
        print(f"{kind}\t{mtime}\t{mtime_text}\t{size}\t{entry.filename}")


def _kind(mode: int) -> str:
    """Return a short file type name from a POSIX mode."""
    if stat.S_ISDIR(mode):
        return "dir"
    if stat.S_ISREG(mode):
        return "file"
    return "other"


def _required_env(name: str) -> str:
    """Read a required environment variable or raise a clear error."""
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


if __name__ == "__main__":
    main()
