"""
SQLite connection handling.

Read-only by design: the risk engine queries the balance sheet, it never
writes to it. Enforced through SQLite's URI mode rather than by convention,
because "we agreed not to write to it" is not a control.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from core.config import database_path


class DatabaseMissingError(FileNotFoundError):
    """Raised when bank.db does not exist yet."""


@contextmanager
def connect(db_path: Path | None = None, read_only: bool = True) -> Iterator[sqlite3.Connection]:
    """
    Open a connection to bank.db.

    Raises a clear error rather than silently creating an empty database —
    SQLite's default behaviour of conjuring a blank file on connect is a
    classic source of "why are all my numbers zero?" confusion.
    """
    path = Path(db_path) if db_path else database_path()

    if not path.exists():
        raise DatabaseMissingError(
            f"Database not found at {path}.\n"
            "Generate it first:  python data/generate_data.py"
        )

    if read_only:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(path)

    try:
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
    finally:
        conn.close()
