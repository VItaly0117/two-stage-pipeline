from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from src.pipeline.stages import (
    DetailsReport,
    ItemRecord,
    NotFound,
    SearchReport,
    Source,
    Store,
    TransientError,
    run_details,
    run_search,
)


class FakeClock:
    """Deterministic monotonic-like wall clock for tests."""

    def __init__(self, initial: float = 1_000_000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class FakeSource:
    """In-memory Source implementation for deterministic stage tests."""

    def __init__(
        self,
        pages_by_query: dict[str, list[list[dict[str, Any]]]] | None = None,
        details_by_id: dict[str, dict[str, Any]] | None = None,
        detail_sequences: dict[str, list[dict[str, Any] | Exception]] | None = None,
        search_error_on_page: dict[str, tuple[int, Exception]] | None = None,
    ) -> None:
        self.pages_by_query = pages_by_query or {}
        self.details_by_id = details_by_id or {}
        self.detail_sequences = {
            item_id: list(seq) for item_id, seq in (detail_sequences or {}).items()
        }
        self.search_error_on_page = search_error_on_page or {}
        self.search_calls: list[str] = []
        self.detail_calls: list[str] = []

    def search_pages(self, query: str) -> Iterator[list[dict[str, Any]]]:
        self.search_calls.append(query)
        pages = self.pages_by_query.get(query, [])
        error_spec = self.search_error_on_page.get(query)
        for idx, page in enumerate(pages):
            if error_spec is not None and idx == error_spec[0]:
                raise error_spec[1]
            yield [dict(item) for item in page]

    def fetch_details(self, item_id: str) -> dict[str, Any]:
        self.detail_calls.append(item_id)
        if item_id in self.detail_sequences and self.detail_sequences[item_id]:
            outcome = self.detail_sequences[item_id].pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return dict(outcome)
        if item_id in self.details_by_id:
            return dict(self.details_by_id[item_id])
        raise NotFound(f"item {item_id!r} not found")


# ---------------------------------------------------------------------------
# Protocol & Schema / Store contracts
# ---------------------------------------------------------------------------


def test_fake_source_conforms_to_source_protocol() -> None:
    assert isinstance(FakeSource(), Source)


def test_store_creates_expected_tables_and_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "pipeline.db"
    with Store(db_path):
        pass

    with sqlite3.connect(db_path) as conn:
        item_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(items)").fetchall()
        }
        checkpoint_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(checkpoints)").fetchall()
        }

    assert item_cols == {
        "id",
        "query",
        "data",
        "details",
        "status",
        "attempts",
        "last_error",
        "updated_at",
    }
    assert checkpoint_cols == {"query", "next_page"}


def test_store_enforces_valid_status_check_constraint(tmp_path: Path) -> None:
    db_path = tmp_path / "pipeline.db"
    with Store(db_path):
        pass

    with sqlite3.connect(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO items (id, query, data, status, attempts, updated_at)
                VALUES ('x', 'q', '{}', 'bogus', 0, 1.0)
                """
            )


def test_store_initial_checkpoint_is_zero(tmp_path: Path) -> None:
    with Store(tmp_path / "pipeline.db") as store:
        assert store.get_checkpoint("unknown") == 0


def test_store_get_item_returns_none_for_missing_id(tmp_path: Path) -> None:
    with Store(tmp_path / "pipeline.db") as store:
        assert store.get_item("missing") is None


def test_store_save_page_rejects_item_missing_id(tmp_path: Path) -> None:
    with Store(tmp_path / "pipeline.db") as store:
        with pytest.raises(ValueError):
            store.save_page("q", [{"title": "no-id"}], next_page=1)
        assert store.get_checkpoint("q") == 0


def test_store_save_page_rejects_non_string_or_empty_id(tmp_path: Path) -> None:
    with Store(tmp_path / "pipeline.db") as store:
        with pytest.raises(ValueError):
            store.save_page("q", [{"id": ""}], next_page=1)
        with pytest.raises(ValueError):
            store.save_page("q", [{"id": 123}], next_page=1)
        assert store.get_checkpoint("q") == 0


def test_store_save_page_rejects_negative_next_page(tmp_path: Path) -> None:
    with Store(tmp_path / "pipeline.db") as store:
        with pytest.raises(ValueError):
            store.save_page("q", [], next_page=-1)


def test_store_claim_pending_rejects_non_positive_batch_size(tmp_path: Path) -> None:
    with Store(tmp_path / "pipeline.db") as store:
        with pytest.raises(ValueError):
            store.claim_pending(0)
        with pytest.raises(ValueError):
            store.claim_pending(-2)


def test_store_reclaim_stale_rejects_negative_duration(tmp_path: Path) -> None:
    with Store(tmp_path / "pipeline.db") as store:
        with pytest.raises(ValueError):
            store.reclaim_stale(-1.0)


def test_store_mark_transient_error_rejects_non_positive_max_attempts(
    tmp_path: Path,
) -> None:
    with Store(tmp_path / "pipeline.db") as store:
        store.save_page("q", [{"id": "a"}], next_page=1)
        with pytest.raises(ValueError):
            store.mark_transient_error("a", "boom", max_attempts=0)


def test_store_mark_methods_raise_key_error_for_unknown_item(tmp_path: Path) -> None:
    with Store(tmp_path / "pipeline.db") as store:
        with pytest.raises(KeyError):
            store.mark_done("missing", {"ok": True})
        with pytest.raises(KeyError):
            store.mark_transient_error("missing", "err", max_attempts=3)
        with pytest.raises(KeyError):
            store.mark_gone("missing", "404")


# ---------------------------------------------------------------------------
# Stage 1: run_search
# ---------------------------------------------------------------------------


def test_run_search_stores_pending_items_and_saves_checkpoint(tmp_path: Path) -> None:
    clock = FakeClock(500.0)
    source = FakeSource(
        pages_by_query={
            "books": [
                [{"id": "b1", "title": "One"}, {"id": "b2", "title": "Two"}],
                [{"id": "b3", "title": "Three"}],
            ]
        }
    )
    with Store(tmp_path / "pipeline.db", now_fn=clock) as store:
        report = run_search(source, store, "books")

        assert report == SearchReport(
            query="books",
            pages_processed=2,
            new_items=3,
            duplicates=0,
            next_page=2,
            completed=True,
        )
        assert store.get_checkpoint("books") == 2

        item = store.get_item("b1")
        assert item == ItemRecord(
            id="b1",
            query="books",
            data={"id": "b1", "title": "One"},
            details=None,
            status="pending",
            attempts=0,
            last_error=None,
            updated_at=500.0,
        )


def test_run_search_handles_empty_results(tmp_path: Path) -> None:
    source = FakeSource(pages_by_query={"empty": []})
    with Store(tmp_path / "pipeline.db") as store:
        report = run_search(source, store, "empty")
        assert report == SearchReport(
            query="empty",
            pages_processed=0,
            new_items=0,
            duplicates=0,
            next_page=0,
            completed=True,
        )
        assert store.get_checkpoint("empty") == 0


def test_run_search_dedupes_within_same_query_and_page(tmp_path: Path) -> None:
    source = FakeSource(
        pages_by_query={
            "q": [
                [{"id": "a", "v": 1}, {"id": "a", "v": 2}],
                [{"id": "a", "v": 3}, {"id": "b", "v": 4}],
            ]
        }
    )
    with Store(tmp_path / "pipeline.db") as store:
        report = run_search(source, store, "q")
        assert report == SearchReport(
            query="q",
            pages_processed=2,
            new_items=2,
            duplicates=2,
            next_page=2,
            completed=True,
        )
        item_a = store.get_item("a")
        assert item_a is not None
        assert item_a.data == {"id": "a", "v": 1}


def test_run_search_dedupes_across_distinct_queries(tmp_path: Path) -> None:
    source = FakeSource(
        pages_by_query={
            "python": [[{"id": "shared-1", "tag": "py"}, {"id": "only-py"}]],
            "sqlite": [[{"id": "shared-1", "tag": "db"}, {"id": "only-db"}]],
        }
    )
    with Store(tmp_path / "pipeline.db") as store:
        first = run_search(source, store, "python")
        second = run_search(source, store, "sqlite")

        assert first.new_items == 2
        assert first.duplicates == 0
        assert second.new_items == 1
        assert second.duplicates == 1

        shared = store.get_item("shared-1")
        assert shared is not None
        assert shared.query == "python"
        assert shared.data == {"id": "shared-1", "tag": "py"}


def test_run_search_respects_max_pages_and_resumes_from_checkpoint(
    tmp_path: Path,
) -> None:
    source = FakeSource(
        pages_by_query={
            "q": [
                [{"id": "i1"}],
                [{"id": "i2"}],
                [{"id": "i3"}],
            ]
        }
    )
    with Store(tmp_path / "pipeline.db") as store:
        part1 = run_search(source, store, "q", max_pages=2)
        assert part1 == SearchReport(
            query="q",
            pages_processed=2,
            new_items=2,
            duplicates=0,
            next_page=2,
            completed=False,
        )
        assert store.get_checkpoint("q") == 2
        assert store.get_item("i3") is None

        part2 = run_search(source, store, "q")
        assert part2 == SearchReport(
            query="q",
            pages_processed=1,
            new_items=1,
            duplicates=0,
            next_page=3,
            completed=True,
        )
        assert store.get_checkpoint("q") == 3
        assert store.get_item("i3") is not None


def test_run_search_resumes_after_interruption_mid_search(tmp_path: Path) -> None:
    failing_source = FakeSource(
        pages_by_query={
            "q": [
                [{"id": "p0"}],
                [{"id": "p1"}],
                [{"id": "p2"}],
                [{"id": "p3"}],
            ]
        },
        search_error_on_page={"q": (2, TransientError("network reset"))},
    )
    db_path = tmp_path / "pipeline.db"
    with Store(db_path) as store:
        with pytest.raises(TransientError, match="network reset"):
            run_search(failing_source, store, "q")

        assert store.get_checkpoint("q") == 2
        assert store.get_item("p0") is not None
        assert store.get_item("p1") is not None
        assert store.get_item("p2") is None

        recovered_source = FakeSource(pages_by_query=failing_source.pages_by_query)
        resumed = run_search(recovered_source, store, "q")
        assert resumed == SearchReport(
            query="q",
            pages_processed=2,
            new_items=2,
            duplicates=0,
            next_page=4,
            completed=True,
        )
        assert store.get_item("p2") is not None
        assert store.get_item("p3") is not None


def test_run_search_zero_max_pages_processes_nothing(tmp_path: Path) -> None:
    source = FakeSource(pages_by_query={"q": [[{"id": "a"}]]})
    with Store(tmp_path / "pipeline.db") as store:
        report = run_search(source, store, "q", max_pages=0)
        assert report == SearchReport(
            query="q",
            pages_processed=0,
            new_items=0,
            duplicates=0,
            next_page=0,
            completed=False,
        )
        assert store.get_item("a") is None
        assert source.search_calls == []


def test_run_search_negative_max_pages_raises_value_error(tmp_path: Path) -> None:
    source = FakeSource()
    with Store(tmp_path / "pipeline.db") as store:
        with pytest.raises(ValueError):
            run_search(source, store, "q", max_pages=-1)


def test_run_search_rolls_back_page_on_invalid_item(tmp_path: Path) -> None:
    source = FakeSource(
        pages_by_query={
            "q": [
                [{"id": "good"}],
                [{"id": "also-good"}, {"missing": "id"}],
            ]
        }
    )
    with Store(tmp_path / "pipeline.db") as store:
        with pytest.raises(ValueError):
            run_search(source, store, "q")

        assert store.get_checkpoint("q") == 1
        assert store.get_item("good") is not None
        assert store.get_item("also-good") is None


# ---------------------------------------------------------------------------
# Stage 2: run_details
# ---------------------------------------------------------------------------


def test_run_details_fetches_pending_items_and_marks_done(tmp_path: Path) -> None:
    clock = FakeClock(200.0)
    source = FakeSource(
        pages_by_query={"q": [[{"id": "a"}], [{"id": "b"}]]},
        details_by_id={"a": {"price": 10}, "b": {"price": 20}},
    )
    with Store(tmp_path / "pipeline.db", now_fn=clock) as store:
        run_search(source, store, "q")
        clock.advance(5.0)
        report = run_details(source, store)

        assert report == DetailsReport(
            claimed=2,
            done=2,
            retried=0,
            failed=0,
            gone=0,
            reclaimed_stale=0,
        )
        item_a = store.get_item("a")
        assert item_a is not None
        assert item_a.status == "done"
        assert item_a.details == {"price": 10}
        assert item_a.last_error is None
        assert item_a.updated_at == 205.0


def test_run_details_handles_gone_items_on_not_found(tmp_path: Path) -> None:
    source = FakeSource(
        pages_by_query={"q": [[{"id": "missing-1"}, {"id": "present-1"}]]},
        details_by_id={"present-1": {"ok": True}},
    )
    with Store(tmp_path / "pipeline.db") as store:
        run_search(source, store, "q")
        report = run_details(source, store)

        assert report == DetailsReport(
            claimed=2,
            done=1,
            retried=0,
            failed=0,
            gone=1,
            reclaimed_stale=0,
        )
        gone_item = store.get_item("missing-1")
        assert gone_item is not None
        assert gone_item.status == "gone"
        assert gone_item.details is None
        assert gone_item.attempts == 0
        assert gone_item.last_error is not None

        # Subsequent retry_failed run must not touch gone items.
        second = run_details(source, store, retry_failed=True)
        assert second.claimed == 0
        assert source.detail_calls == ["missing-1", "present-1"]


def test_run_details_transient_error_stays_pending_before_max_attempts(
    tmp_path: Path,
) -> None:
    source = FakeSource(
        pages_by_query={"q": [[{"id": "flaky"}]]},
        detail_sequences={"flaky": [TransientError("timeout")]},
    )
    with Store(tmp_path / "pipeline.db") as store:
        run_search(source, store, "q")
        report = run_details(source, store, limit=1, max_attempts=3)

        assert report == DetailsReport(
            claimed=1,
            done=0,
            retried=1,
            failed=0,
            gone=0,
            reclaimed_stale=0,
        )
        item = store.get_item("flaky")
        assert item is not None
        assert item.status == "pending"
        assert item.attempts == 1
        assert item.last_error == "timeout"


def test_run_details_marks_failed_after_max_attempts_then_retry_failed_recovers(
    tmp_path: Path,
) -> None:
    source = FakeSource(
        pages_by_query={"q": [[{"id": "flaky"}]]},
        detail_sequences={
            "flaky": [
                TransientError("err 1"),
                TransientError("err 2"),
                {"recovered": True},
            ]
        },
    )
    with Store(tmp_path / "pipeline.db") as store:
        run_search(source, store, "q")

        first = run_details(source, store, max_attempts=2)
        assert first == DetailsReport(
            claimed=2,
            done=0,
            retried=1,
            failed=1,
            gone=0,
            reclaimed_stale=0,
        )
        failed_item = store.get_item("flaky")
        assert failed_item is not None
        assert failed_item.status == "failed"
        assert failed_item.attempts == 2
        assert failed_item.last_error == "err 2"

        # Without retry_failed=True, failed items are skipped.
        skipped = run_details(source, store, retry_failed=False, max_attempts=2)
        assert skipped.claimed == 0

        # With retry_failed=True, failed item is retried and succeeds.
        retried = run_details(source, store, retry_failed=True, max_attempts=2)
        assert retried == DetailsReport(
            claimed=1,
            done=1,
            retried=0,
            failed=0,
            gone=0,
            reclaimed_stale=0,
        )
        done_item = store.get_item("flaky")
        assert done_item is not None
        assert done_item.status == "done"
        assert done_item.details == {"recovered": True}
        assert done_item.last_error is None


def test_run_details_retry_failed_stops_without_infinite_loop_on_persistent_error(
    tmp_path: Path,
) -> None:
    source = FakeSource(
        pages_by_query={"q": [[{"id": "broken"}]]},
        detail_sequences={
            "broken": [
                TransientError("e1"),
                TransientError("e2"),
                TransientError("e3"),
                TransientError("e4"),
            ]
        },
    )
    with Store(tmp_path / "pipeline.db") as store:
        run_search(source, store, "q")
        run_details(source, store, max_attempts=2)

        report = run_details(source, store, retry_failed=True, max_attempts=2)
        assert report == DetailsReport(
            claimed=2,
            done=0,
            retried=1,
            failed=1,
            gone=0,
            reclaimed_stale=0,
        )
        item = store.get_item("broken")
        assert item is not None
        assert item.status == "failed"
        assert item.attempts == 2
        assert item.last_error == "e4"


def test_run_details_respects_limit_and_batches(tmp_path: Path) -> None:
    source = FakeSource(
        pages_by_query={
            "q": [[{"id": "i1"}, {"id": "i2"}, {"id": "i3"}, {"id": "i4"}, {"id": "i5"}]]
        },
        details_by_id={f"i{n}": {"n": n} for n in range(1, 6)},
    )
    with Store(tmp_path / "pipeline.db") as store:
        run_search(source, store, "q")

        first = run_details(source, store, limit=3, batch_size=2)
        assert first.claimed == 3
        assert first.done == 3

        second = run_details(source, store, batch_size=2)
        assert second.claimed == 2
        assert second.done == 2


def test_run_details_reclaims_stale_running_rows_older_than_15_minutes(
    tmp_path: Path,
) -> None:
    clock = FakeClock(10_000.0)
    db_path = tmp_path / "pipeline.db"
    source = FakeSource(
        pages_by_query={"q": [[{"id": "stale"}, {"id": "fresh"}]]},
        details_by_id={"stale": {"ok": "stale"}, "fresh": {"ok": "fresh"}},
    )
    with Store(db_path, now_fn=clock) as store:
        run_search(source, store, "q")

        # Claim both rows at t=10_000.0 via external store / direct claim.
        claimed = store.claim_pending(batch_size=2)
        assert [item.id for item in claimed] == ["stale", "fresh"]

        # Simulate "fresh" having updated at t=10_100.0 while "stale" stayed at t=10_000.0.
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE items SET updated_at = ? WHERE id = ?",
                (10_100.0, "fresh"),
            )

        # Advance to t=10_901.0:
        # - "stale" age = 901s (> 900s / 15 min) -> reclaimed and processed
        # - "fresh" age = 801s (<= 900s) -> stays running
        clock.advance(901.0)
        report = run_details(source, store)

        assert report == DetailsReport(
            claimed=1,
            done=1,
            retried=0,
            failed=0,
            gone=0,
            reclaimed_stale=1,
        )
        stale_item = store.get_item("stale")
        fresh_item = store.get_item("fresh")
        assert stale_item is not None and stale_item.status == "done"
        assert fresh_item is not None and fresh_item.status == "running"


def test_run_details_does_not_reclaim_running_row_at_exact_15_minutes(
    tmp_path: Path,
) -> None:
    clock = FakeClock(5_000.0)
    source = FakeSource(
        pages_by_query={"q": [[{"id": "boundary"}]]},
        details_by_id={"boundary": {"ok": True}},
    )
    with Store(tmp_path / "pipeline.db", now_fn=clock) as store:
        run_search(source, store, "q")
        store.claim_pending(batch_size=1)

        clock.advance(900.0)
        report = run_details(source, store)
        assert report.reclaimed_stale == 0
        assert report.claimed == 0
        item = store.get_item("boundary")
        assert item is not None and item.status == "running"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limit": -1},
        {"max_attempts": 0},
        {"max_attempts": -3},
        {"batch_size": 0},
        {"batch_size": -1},
    ],
)
def test_run_details_rejects_invalid_arguments(
    tmp_path: Path, kwargs: dict[str, int]
) -> None:
    source = FakeSource()
    with Store(tmp_path / "pipeline.db") as store:
        with pytest.raises(ValueError):
            run_details(source, store, **kwargs)


# ---------------------------------------------------------------------------
# Stage independence & concurrent store access
# ---------------------------------------------------------------------------


def test_stages_run_independently_details_before_search_finishes(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "pipeline.db"
    source = FakeSource(
        pages_by_query={
            "q": [
                [{"id": "a"}],
                [{"id": "b"}],
            ]
        },
        details_by_id={"a": {"v": 1}, "b": {"v": 2}},
    )

    with Store(db_path) as search_store, Store(db_path) as details_store:
        # Stage 2 before any search pages exist.
        empty_details = run_details(source, details_store)
        assert empty_details.claimed == 0

        # Stage 1 fetches page 0 only.
        s1 = run_search(source, search_store, "q", max_pages=1)
        assert s1.new_items == 1
        assert s1.completed is False

        # Stage 2 processes page 0 items before Stage 1 finishes.
        d1 = run_details(source, details_store)
        assert d1.claimed == 1
        assert d1.done == 1
        assert details_store.get_item("a") is not None
        assert details_store.get_item("a").status == "done"  # type: ignore[union-attr]

        # Stage 1 resumes and finishes page 1.
        s2 = run_search(source, search_store, "q")
        assert s2.new_items == 1
        assert s2.completed is True

        # Stage 2 processes only the newly discovered item 'b'.
        d2 = run_details(source, details_store)
        assert d2.claimed == 1
        assert d2.done == 1
        assert source.detail_calls == ["a", "b"]


def test_parallel_workers_with_separate_stores_do_not_double_claim(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "pipeline.db"
    clock = FakeClock(1_000.0)
    source = FakeSource(
        pages_by_query={"q": [[{"id": "x1"}, {"id": "x2"}, {"id": "x3"}]]}
    )

    with Store(db_path, now_fn=clock) as w1, Store(db_path, now_fn=clock) as w2:
        run_search(source, w1, "q")

        batch1 = w1.claim_pending(batch_size=2)
        batch2 = w2.claim_pending(batch_size=2)

        assert [r.id for r in batch1] == ["x1", "x2"]
        assert [r.id for r in batch2] == ["x3"]
