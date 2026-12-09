"""Two-stage collection pipeline: search stubs first, fill in details second.

The stages talk only through the database, so they can run in any order, in separate
processes, and be restarted at any point:

* ``run_search`` walks the paginated results of a query, stores one row per item
  (deduplicated by id) and records a checkpoint after every page, so an interrupted
  search resumes where it stopped.
* ``run_details`` claims pending rows in batches, fetches the full record and marks the
  row ``done``, ``gone`` (404-like), or retries it up to ``max_attempts`` before ``failed``.
  Rows left ``running`` by a crashed worker are returned to the queue after 15 minutes.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self, runtime_checkable

STALE_AFTER_SECONDS = 15 * 60


class NotFound(Exception):
    """The item no longer exists at the source (permanent)."""


class TransientError(Exception):
    """A temporary failure (timeout, 5xx, rate limit); worth retrying."""


@runtime_checkable
class Source(Protocol):
    def search_pages(self, query: str) -> Iterator[list[dict[str, Any]]]: ...

    def fetch_details(self, item_id: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ItemRecord:
    id: str
    query: str
    data: dict[str, Any]
    details: dict[str, Any] | None
    status: str
    attempts: int
    last_error: str | None
    updated_at: float


@dataclass(frozen=True)
class SearchReport:
    query: str
    pages_processed: int
    new_items: int
    duplicates: int
    next_page: int
    completed: bool


@dataclass(frozen=True)
class DetailsReport:
    claimed: int
    done: int
    retried: int
    failed: int
    gone: int
    reclaimed_stale: int


_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    data TEXT NOT NULL,
    details TEXT,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'running', 'done', 'failed', 'gone')),
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS items_status ON items (status);
CREATE TABLE IF NOT EXISTS checkpoints (
    query TEXT PRIMARY KEY,
    next_page INTEGER NOT NULL
);
"""


class Store:
    """SQLite storage for both stages. Safe to open from several processes."""

    def __init__(self, path: str | Path, now_fn: Callable[[], float] = time.time) -> None:
        self._now = now_fn
        self._conn = sqlite3.connect(str(path), isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=10000")
        self._conn.executescript(_SCHEMA)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _record(row: sqlite3.Row) -> ItemRecord:
        return ItemRecord(
            id=row["id"],
            query=row["query"],
            data=json.loads(row["data"]),
            details=None if row["details"] is None else json.loads(row["details"]),
            status=row["status"],
            attempts=row["attempts"],
            last_error=row["last_error"],
            updated_at=row["updated_at"],
        )

    def _begin(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    # -- stage 1 ----------------------------------------------------------
    def get_checkpoint(self, query: str) -> int:
        row = self._conn.execute(
            "SELECT next_page FROM checkpoints WHERE query = ?", (query,)
        ).fetchone()
        return 0 if row is None else int(row["next_page"])

    def get_item(self, item_id: str) -> ItemRecord | None:
        row = self._conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
        return None if row is None else self._record(row)

    def save_page(self, query: str, items: list[dict[str, Any]], next_page: int) -> tuple[int, int]:
        """Store one page of stubs and move the checkpoint, atomically.

        Returns ``(new_items, duplicates)``. Nothing is written if any item is invalid.
        """
        if next_page < 0:
            raise ValueError("next_page must not be negative")
        for item in items:
            item_id = item.get("id")
            if not isinstance(item_id, str) or not item_id:
                raise ValueError(f"item needs a non-empty string 'id': {item!r}")
        now = self._now()
        new = 0
        self._begin()
        try:
            for item in items:
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO items (id, query, data, status, attempts, updated_at) "
                    "VALUES (?, ?, ?, 'pending', 0, ?)",
                    (item["id"], query, json.dumps(item), now),
                )
                new += cur.rowcount
            self._conn.execute(
                "INSERT INTO checkpoints (query, next_page) VALUES (?, ?) "
                "ON CONFLICT(query) DO UPDATE SET next_page = excluded.next_page",
                (query, next_page),
            )
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        return new, len(items) - new

    # -- stage 2 ----------------------------------------------------------
    def claim_pending(self, batch_size: int) -> list[ItemRecord]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        now = self._now()
        self._begin()
        try:
            ids = [
                r["id"]
                for r in self._conn.execute(
                    "SELECT id FROM items WHERE status = 'pending' ORDER BY rowid LIMIT ?",
                    (batch_size,),
                )
            ]
            for item_id in ids:
                self._conn.execute(
                    "UPDATE items SET status = 'running', updated_at = ? WHERE id = ?",
                    (now, item_id),
                )
            claimed = [self.get_item(item_id) for item_id in ids]
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        return [c for c in claimed if c is not None]

    def reclaim_stale(self, older_than_seconds: float) -> int:
        """Return ``running`` rows untouched for longer than the given time to ``pending``."""
        if older_than_seconds < 0:
            raise ValueError("older_than_seconds must not be negative")
        cutoff = self._now() - older_than_seconds
        cur = self._conn.execute(
            "UPDATE items SET status = 'pending', updated_at = ? "
            "WHERE status = 'running' AND updated_at < ?",
            (self._now(), cutoff),
        )
        return cur.rowcount

    def reset_failed(self) -> int:
        """Give failed rows a fresh set of attempts."""
        cur = self._conn.execute(
            "UPDATE items SET status = 'pending', attempts = 0, updated_at = ? "
            "WHERE status = 'failed'",
            (self._now(),),
        )
        return cur.rowcount

    def _require(self, item_id: str) -> ItemRecord:
        item = self.get_item(item_id)
        if item is None:
            raise KeyError(item_id)
        return item

    def mark_done(self, item_id: str, details: dict[str, Any]) -> None:
        self._require(item_id)
        self._conn.execute(
            "UPDATE items SET status = 'done', details = ?, last_error = NULL, updated_at = ? "
            "WHERE id = ?",
            (json.dumps(details), self._now(), item_id),
        )

    def mark_gone(self, item_id: str, reason: str) -> None:
        self._require(item_id)
        self._conn.execute(
            "UPDATE items SET status = 'gone', last_error = ?, updated_at = ? WHERE id = ?",
            (reason, self._now(), item_id),
        )

    def mark_transient_error(self, item_id: str, error: str, max_attempts: int) -> str:
        """Count a failed attempt. Returns the new status: ``pending`` or ``failed``."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        item = self._require(item_id)
        attempts = item.attempts + 1
        status = "failed" if attempts >= max_attempts else "pending"
        self._conn.execute(
            "UPDATE items SET status = ?, attempts = ?, last_error = ?, updated_at = ? "
            "WHERE id = ?",
            (status, attempts, error, self._now(), item_id),
        )
        return status


def run_search(
    source: Source, store: Store, query: str, max_pages: int | None = None
) -> SearchReport:
    """Stage 1: collect item stubs for ``query``, resuming from the stored checkpoint."""
    if max_pages is not None and max_pages < 0:
        raise ValueError("max_pages must not be negative")
    start = store.get_checkpoint(query)
    if max_pages == 0:
        return SearchReport(query, 0, 0, 0, start, completed=False)

    pages = new_items = duplicates = 0
    index = 0
    completed = True
    for page in source.search_pages(query):
        if index < start:  # already stored in an earlier run
            index += 1
            continue
        if max_pages is not None and pages >= max_pages:
            completed = False
            break
        new, dup = store.save_page(query, page, next_page=index + 1)
        index += 1
        pages += 1
        new_items += new
        duplicates += dup
    return SearchReport(
        query=query,
        pages_processed=pages,
        new_items=new_items,
        duplicates=duplicates,
        next_page=store.get_checkpoint(query),
        completed=completed,
    )


def run_details(
    source: Source,
    store: Store,
    limit: int | None = None,
    retry_failed: bool = False,
    max_attempts: int = 5,
    batch_size: int = 20,
) -> DetailsReport:
    """Stage 2: fetch full records for pending items. ``limit`` caps claims in this call."""
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    reclaimed = store.reclaim_stale(STALE_AFTER_SECONDS)
    if retry_failed:
        store.reset_failed()

    claimed = done = retried = failed = gone = 0
    while limit is None or claimed < limit:
        size = batch_size if limit is None else min(batch_size, limit - claimed)
        batch = store.claim_pending(size)
        if not batch:
            break
        for item in batch:
            claimed += 1
            try:
                details = source.fetch_details(item.id)
            except NotFound as exc:
                store.mark_gone(item.id, str(exc) or "not found")
                gone += 1
            except TransientError as exc:
                status = store.mark_transient_error(item.id, str(exc), max_attempts)
                if status == "failed":
                    failed += 1
                else:
                    retried += 1
            else:
                store.mark_done(item.id, details)
                done += 1
    return DetailsReport(
        claimed=claimed,
        done=done,
        retried=retried,
        failed=failed,
        gone=gone,
        reclaimed_stale=reclaimed,
    )
