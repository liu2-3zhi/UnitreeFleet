"""Archive log files from earlier application runs before opening the log handler."""

import re
import sys
from datetime import datetime
from pathlib import Path


# In packaged builds the log directory sits beside the executable.
_APP_FILE = sys.executable if getattr(sys, "frozen", False) else __file__
LOG_DIR = Path(_APP_FILE).resolve().parent / "logs"
_LOG_TIMESTAMP = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?=\s)")
_ROTATED_LOG = re.compile(r"app\.log\.[0-9]+")


def _start_time(source: Path) -> datetime:
    with source.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            match = _LOG_TIMESTAMP.match(line)
            if match is not None:
                try:
                    return datetime.fromisoformat(match[1])
                except ValueError:
                    continue
    return datetime.fromtimestamp(source.stat().st_mtime)


def archive_previous_logs(log_dir: Path) -> None:
    archive = log_dir / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    active = log_dir / "app.log"
    rotated = sorted(path for path in log_dir.iterdir()
                     if _ROTATED_LOG.fullmatch(path.name) and path.is_file())
    # Move the active log first so a locked file leaves the rotations in place.
    for source in (active, *rotated):
        if not source.is_file():
            continue
        stem = _start_time(source).strftime("%Y-%m-%d_%H-%M-%S")
        destination = archive / f"{stem}.log"
        index = 2
        while True:
            try:
                destination.touch(exist_ok=False)
                break
            except FileExistsError:
                destination = archive / f"{stem}_{index}.log"
                index += 1
        try:
            source.replace(destination)
        except OSError:
            destination.unlink(missing_ok=True)
            raise
