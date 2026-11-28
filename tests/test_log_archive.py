import os
from datetime import datetime

import pytest

from log_archive import archive_previous_logs


def test_archives_active_and_rotated_logs_without_replacing_existing_archive(tmp_path):
    logs = tmp_path / "logs"
    archive = logs / "archive"
    archive.mkdir(parents=True)
    active = b"2026-11-28 22:10:03  INFO      first\n2026-11-28 22:17:01  INFO      last\n"
    rotated = b"previous traceback\n2026-11-28 21:56:02  INFO      older\n"
    (logs / "app.log").write_bytes(active)
    (logs / "app.log.1").write_bytes(rotated)
    (logs / "other.log").write_bytes(b"other")
    existing = archive / "2026-11-28_22-10-03.log"
    existing.write_bytes(b"previous archive")

    archive_previous_logs(logs)
    archive_previous_logs(logs)

    assert existing.read_bytes() == b"previous archive"
    assert (archive / "2026-11-28_22-10-03_2.log").read_bytes() == active
    assert (archive / "2026-11-28_21-56-02.log").read_bytes() == rotated
    assert {path.name for path in logs.iterdir()} == {"archive", "other.log"}


def test_timestamp_falls_back_to_file_time_for_unformatted_log(tmp_path):
    active = tmp_path / "app.log"
    active.write_bytes(b"incomplete log")
    os.utime(active, (1700000000, 1700000000))
    expected = datetime.fromtimestamp(active.stat().st_mtime)

    archive_previous_logs(tmp_path)

    destination = tmp_path / "archive" / expected.strftime("%Y-%m-%d_%H-%M-%S.log")
    assert destination.read_bytes() == b"incomplete log"


def test_failed_move_leaves_source_and_removes_reserved_archive(tmp_path, monkeypatch):
    active = tmp_path / "app.log"
    content = b"2026-11-28 22:10:03  INFO      first\n"
    active.write_bytes(content)

    def locked(*_args):
        raise PermissionError("log is already open")

    monkeypatch.setattr(type(active), "replace", locked)
    with pytest.raises(PermissionError):
        archive_previous_logs(tmp_path)

    assert active.read_bytes() == content
    assert not list((tmp_path / "archive").iterdir())
