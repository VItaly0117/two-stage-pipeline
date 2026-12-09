# two-stage-pipeline

A collection pipeline split in two stages that only talk through the database, so each can run, fail and restart on its own.

1. **Search** (`run_search`): walks a query's pages, stores one row per item (deduplicated by id) and saves a checkpoint after every page. An interrupted search resumes from the checkpoint; a page with an invalid item is rolled back as a whole.
2. **Details** (`run_details`): claims pending rows in batches, fetches the full record and marks it `done`; `NotFound` becomes `gone`, `TransientError` is retried up to `max_attempts` and then `failed` (`retry_failed=True` gives failed rows a fresh set of attempts). Rows left `running` by a crashed worker are reclaimed after 15 minutes.

The data source is a small `Source` protocol (`search_pages`, `fetch_details`), so any site or API can be plugged in. Python 3.12+, standard library only. Tests: `pytest -q` (36 tests).
