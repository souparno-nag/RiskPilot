"""T7.1: stored runs for the hosted demo (`adapters.run_store`). tmp_path only."""

from __future__ import annotations

import dataclasses
import datetime as dt

from test_dashboard import stored_run

from riskpilot.adapters import run_store


def at(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, tzinfo=dt.timezone.utc)


def test_round_trip(tmp_path):
    run = stored_run(dt.date(2020, 3, 20))
    path = run_store.save(run, tmp_path)
    assert path.name == "2020-03-20_20261201T093000Z.json"
    back = run_store.load(path)
    assert dataclasses.replace(back, path=None) == run
    assert back.investigations[0].evidence_chain[0].result_values == {"benchmark_vol": 0.78}
    assert back.guardrail.claims[0].status == "verified"


def test_latest_prefers_the_date_then_the_newest(tmp_path):
    march, june = dt.date(2020, 3, 20), dt.date(2024, 6, 28)
    run_store.save(dataclasses.replace(stored_run(march), run_at=at(1)), tmp_path)
    run_store.save(dataclasses.replace(stored_run(march), run_at=at(3)), tmp_path)
    run_store.save(dataclasses.replace(stored_run(june), run_at=at(5)), tmp_path)
    assert run_store.latest(march, tmp_path).run_at == at(3)
    assert run_store.latest(dt.date(2021, 1, 4), tmp_path).as_of == june  # no same-date run: newest
    assert run_store.latest(None, tmp_path).run_at == at(5)


def test_unreadable_files_are_skipped(tmp_path):
    assert run_store.latest(None, tmp_path / "missing") is None
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert run_store.latest(None, tmp_path) is None
    run_store.save(stored_run(dt.date(2020, 3, 20)), tmp_path)
    assert run_store.latest(None, tmp_path).as_of == dt.date(2020, 3, 20)


def test_only_checked_commentary_is_storable():
    assert not run_store.storable({"final_commentary": {"portfolio_summary": "x"}})
    assert not run_store.storable({"guardrail": object()})
    assert run_store.storable({"final_commentary": {"portfolio_summary": "x"}, "guardrail": object()})
