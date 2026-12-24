"""
Fetches the encrypted logs that earlier runs left on GitHub, for the weekly review.

    python3 -m bot.fetch_logs FOLDER

GitHub deletes saved files after 90 days, which is less than a season. So every review
saves one file with everything so far, and the next one starts from there.
"""

from __future__ import annotations

import io
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

from bot import github

LARGEST = 60_000_000  # bytes, far above what a season needs
OVERLAP = timedelta(days=2)  # reading a record twice is harmless, missing one isn't


def _when(item: dict) -> datetime:
    return datetime.fromisoformat(item["created_at"].replace("Z", "+00:00"))


def unpack(data: bytes, name: int, folder: Path) -> int:
    """Saves only the logs, under names chosen here rather than by the zip file."""
    saved = 0
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for entry in archive.infolist():
            if entry.filename.endswith(".enc") and entry.file_size <= LARGEST:
                (folder / f"{name}-{saved}.enc").write_bytes(archive.read(entry))
                saved += 1
    return saved


def fetch(folder: Path) -> tuple[int, int]:
    """How many logs were saved, and how many couldn't be."""
    folder.mkdir(parents=True, exist_ok=True)
    wanted = github.artifacts("season-log")[:1]
    runs = github.artifacts("forecast-log", pages=20)
    if wanted:
        since = _when(wanted[0]) - OVERLAP
        runs = [item for item in runs if _when(item) >= since]
    saved = failed = 0
    for item in wanted + runs:
        try:
            data = github.download(f"/actions/artifacts/{item['id']}/zip")
            saved += unpack(data, item["id"], folder)
        except zipfile.BadZipFile:
            print(f"Skipped log {item['id']}, which is damaged")
        except github.TROUBLE as error:
            if getattr(error, "code", None) in {404, 410}:
                print(f"Skipped log {item['id']}, which GitHub has deleted")
                continue
            print(f"Couldn't fetch log {item['id']} ({type(error).__name__})")
            failed += 1
    return saved, failed


def main() -> int:
    saved, failed = fetch(Path(sys.argv[1]))
    print(f"Fetched {saved} log(s), and {failed} couldn't be fetched")
    # Going on without the older logs would lose them for good at the next save.
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
