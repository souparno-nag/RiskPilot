"""T1.2: market data adapter (Design §10.0). No network: yfinance is faked."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from riskpilot.adapters import market_data as md
from riskpilot.adapters.config_loader import load_config
from riskpilot.core.diagnostics import call_tool
from riskpilot.core.returns import compute_returns
from riskpilot.graph.routers import data_quality_router, escalation_router
from riskpilot.models import Escalation

TZ = dt.timezone.utc
NOW = dt.datetime(2026, 11, 27, 22, 0, tzinfo=TZ)  # Friday evening, after the close

EXPECTED_UNIVERSE = {
    # 5 holdings
    "AAPL", "MSFT", "NVDA", "JPM", "XOM",
    # benchmark + 3 sector ETFs
    "SPY", "XLK", "XLF", "XLE",
    # 10 peers not already held
    "GOOGL", "ORCL", "AMD", "INTC", "AVGO", "BAC", "GS", "WFC", "CVX", "COP",
}  # fmt: skip


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any real yfinance call in this module is a test bug."""
    import yfinance

    def boom(*a, **k):
        raise AssertionError("test tried to reach yfinance")

    monkeypatch.setattr(yfinance, "download", boom)
    monkeypatch.setattr(yfinance, "Ticker", boom)


@pytest.fixture
def cfg():
    return load_config(benchmark_probe=lambda t: True)


class FakeDownloader:
    """Deterministic business-day prices and volume, recording every call."""

    def __init__(self, *, missing=(), last_date=dt.date(2026, 11, 27), ends=None, fail=None):
        self.missing = set(missing)
        self.last_date = last_date
        self.ends = ends or {}  # ticker → its own last data date
        self.fail = fail
        self.calls: list[tuple[list[str], dt.date, dt.date]] = []

    @property
    def tickers_requested(self) -> list[str]:
        return [t for tickers, _, _ in self.calls for t in tickers]

    def __call__(self, tickers, start, end):
        self.calls.append((list(tickers), start, end))
        if self.fail is not None:
            raise self.fail
        out = {}
        for t in tickers:
            if t in self.missing:
                continue
            idx = pd.bdate_range(start, min(end, self.ends.get(t, self.last_date)))
            seed = sum(map(ord, t))
            rng = np.random.default_rng(seed)
            prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
            out[t] = pd.DataFrame(
                {"adj_close": prices, "volume": 1e6 + seed + np.arange(len(idx))},
                index=idx,
            )
        return out


def fetch(cfg, tmp_path, downloader, *, now=NOW, **kw):
    return md.fetch_panel(
        cfg, cache_dir=tmp_path, downloader=downloader, clock=lambda: now, **kw
    )


# --------------------------------------------------------------------------
# Named tests (tasks.md T1.2, design §15)
# --------------------------------------------------------------------------


def test_universe_includes_context_tickers(cfg, tmp_path):
    dl = FakeDownloader()
    panel = fetch(cfg, tmp_path, dl)

    assert len(dl.tickers_requested) == 19
    assert set(dl.tickers_requested) == EXPECTED_UNIVERSE
    assert set(panel.context_tickers) == EXPECTED_UNIVERSE - set(panel.portfolio_tickers)
    assert {"SPY", "XLK", "XLF", "XLE", "GOOGL", "COP"} <= set(panel.context_tickers)
    assert list(panel.adj_close.columns) == panel.universe
    assert panel.unavailable == {}


def test_cache_invalidates_when_stale(cfg, tmp_path):
    first = FakeDownloader()
    fetch(cfg, tmp_path, first)
    assert len(first.tickers_requested) == 19

    # Within max_age_hours (24): served from cache, nothing downloaded.
    fresh = FakeDownloader()
    fetch(cfg, tmp_path, fresh, now=NOW + dt.timedelta(hours=12))
    assert fresh.calls == []

    # Older than the TTL: the cache must not be served.
    stale = FakeDownloader()
    panel = fetch(cfg, tmp_path, stale, now=NOW + dt.timedelta(hours=25))
    assert set(stale.tickers_requested) == EXPECTED_UNIVERSE
    assert panel.fetched_at == NOW + dt.timedelta(hours=25)


def test_cache_invalidates_when_data_lags_as_of(cfg, tmp_path):
    # Fresh fetch, but the source's data stopped a week before as_of.
    lagging = FakeDownloader(last_date=dt.date(2026, 11, 20))
    panel = fetch(cfg, tmp_path, lagging)
    assert panel.last_data_date == dt.date(2026, 11, 20)
    assert md.is_stale(panel.last_data_date, panel.as_of, 3)

    # One hour later the fetch-age rule alone would serve it; the lag rule refuses.
    again = FakeDownloader()
    fetch(cfg, tmp_path, again, now=NOW + dt.timedelta(hours=1))
    assert set(again.tickers_requested) == EXPECTED_UNIVERSE


def test_panel_carries_volume(cfg, tmp_path):
    panel = fetch(cfg, tmp_path, FakeDownloader())

    assert panel.volume.shape == panel.adj_close.shape
    assert panel.volume.index.equals(panel.adj_close.index)
    assert list(panel.volume.columns) == list(panel.adj_close.columns)
    assert panel.volume.notna().all().all()
    assert (panel.volume > 0).all().all()

    # Volume survives the cache round-trip too.
    cached = fetch(cfg, tmp_path, FakeDownloader(), now=NOW + dt.timedelta(hours=1))
    pd.testing.assert_frame_equal(cached.volume, panel.volume, check_freq=False)

    # ...and reaches InvestigationState: the Send payload carries the panel (T5.2).
    escalation = Escalation("NVDA", "anomaly_high", "medium", {})
    state = {"panel": panel, "returns": None, "snapshot": None, "backtest": {}, "escalations": [escalation]}
    (send,) = escalation_router(state, cfg)
    assert send.arg["panel"].volume is panel.volume
    vol_call = call_tool("check_volume_profile", {"ticker": "NVDA", "date": "2026-11-27"}, send.arg)
    assert vol_call.error is None and vol_call.result_values["volume"] > 0


def test_missing_context_ticker_does_not_fail_run(cfg, tmp_path):
    panel = fetch(cfg, tmp_path, FakeDownloader(missing={"GOOGL", "XLE", "CVX", "COP"}))

    assert set(panel.unavailable) == {"GOOGL", "XLE", "CVX", "COP"}
    assert "no data" in panel.unavailable["GOOGL"]
    assert "GOOGL" not in panel.adj_close.columns
    assert "XLE" not in panel.volume.columns
    # Tier membership is the configured one; availability is in `unavailable`.
    assert "GOOGL" in panel.context_tickers
    # Holdings are untouched.
    assert set(panel.portfolio_tickers) <= set(panel.adj_close.columns)

    # The tool half (T4.1): a missing peer is an error result, never an exception.
    returns = compute_returns(panel, cfg.thresholds.min_observations).returns
    peer_map = cfg.thresholds.investigator.peer_map
    state = {"returns": returns, "panel": panel, "benchmark": "SPY"}

    xom = call_tool("check_peer_correlation", {"ticker": "XOM", "window": 20},
                    {**state, "peers": peer_map["XOM"]})  # CVX and COP both missing
    assert xom.error == "peer_data_unavailable"
    assert xom.result_values["message"] == "peer data unavailable for XOM: CVX, COP"

    aapl = call_tool("check_peer_correlation", {"ticker": "AAPL", "window": 20},
                     {**state, "peers": peer_map["AAPL"]})  # MSFT present, GOOGL missing
    assert aapl.error is None
    assert aapl.result_values["peers_used"] == ["MSFT"]
    assert aapl.result_values["peers_missing"] == ["GOOGL"]

    integrity = call_tool("check_data_integrity", {"ticker": "GOOGL", "date": "2026-11-20"},
                          {**state, "peers": []})
    assert integrity.error == "data_unavailable"
    assert "GOOGL" in integrity.result_values["message"]
    assert "no data" in integrity.result_values["message"]  # the fetch's reason is carried


def test_as_of_truncates_future_rows(cfg, tmp_path):
    as_of = dt.date(2020, 3, 20)
    panel = fetch(cfg, tmp_path, FakeDownloader(), as_of=as_of)

    assert panel.as_of == as_of
    assert panel.adj_close.index.max() == pd.Timestamp(as_of)
    assert (panel.adj_close.index <= pd.Timestamp(as_of)).all()
    assert (panel.volume.index <= pd.Timestamp(as_of)).all()
    assert panel.last_data_date == as_of
    assert len(panel.adj_close) == md.required_rows(cfg)


def test_historical_run_not_flagged_stale(cfg, tmp_path):
    as_of = dt.date(2020, 3, 20)
    fetch(cfg, tmp_path, FakeDownloader(), as_of=as_of)

    # Months later, far past max_age_hours: rows up to as_of can't have changed,
    # so the historical cache is still served and the data is not stale.
    later = FakeDownloader()
    panel = fetch(cfg, tmp_path, later, as_of=as_of, now=NOW + dt.timedelta(days=200))
    assert later.calls == []
    assert panel.last_data_date == as_of
    assert not md.is_stale(
        panel.last_data_date, as_of, cfg.thresholds.cache.max_data_lag_business_days
    )
    # The router shares that rule, measured from the run's as_of, not the clock.
    state = {"panel": panel, "as_of": as_of, "refetch_count": 0}
    assert data_quality_router(state, cfg) == "proceed"


# --------------------------------------------------------------------------
# Supporting tests
# --------------------------------------------------------------------------


def test_window_includes_backtest_warmup(cfg, tmp_path):
    panel = fetch(cfg, tmp_path, FakeDownloader())
    # lookback (504) + backtest warm-up (250) + 1 row consumed by the first return
    assert len(panel.adj_close) == 504 + 250 + 1 == md.required_rows(cfg)
    assert panel.adj_close.index.is_monotonic_increasing


def test_deleted_cache_file_triggers_refetch(cfg, tmp_path):
    fetch(cfg, tmp_path, FakeDownloader())
    md.cache_path(tmp_path, "NVDA").unlink()

    dl = FakeDownloader()
    fetch(cfg, tmp_path, dl, now=NOW + dt.timedelta(hours=1))
    assert dl.tickers_requested == ["NVDA"]


def test_refresh_bypasses_valid_cache(cfg, tmp_path):
    fetch(cfg, tmp_path, FakeDownloader())
    dl = FakeDownloader()
    fetch(cfg, tmp_path, dl, now=NOW + dt.timedelta(hours=1), refresh=True)
    assert set(dl.tickers_requested) == EXPECTED_UNIVERSE


def test_historical_run_refetches_when_cache_does_not_cover_window(cfg, tmp_path):
    fetch(cfg, tmp_path, FakeDownloader())  # live cache: ~2023-2026
    dl = FakeDownloader()
    panel = fetch(cfg, tmp_path, dl, as_of=dt.date(2020, 3, 20), now=NOW + dt.timedelta(hours=1))

    assert set(dl.tickers_requested) == EXPECTED_UNIVERSE
    # The refetch spans the union, so the live history isn't evicted.
    _, start, end = dl.calls[0]
    assert start <= md.window_start(dt.date(2020, 3, 20), md.required_rows(cfg))
    assert end == NOW.date()
    assert len(panel.adj_close) == md.required_rows(cfg)

    live_again = FakeDownloader()
    fetch(cfg, tmp_path, live_again, now=NOW + dt.timedelta(hours=2))
    assert live_again.calls == []


def test_historical_cache_fetched_on_as_of_is_not_trusted(cfg, tmp_path):
    # Fetched mid-session on as_of itself: that day's bar may not be final.
    as_of = NOW.date()
    fetch(cfg, tmp_path, FakeDownloader(), as_of=as_of)
    dl = FakeDownloader()
    fetch(cfg, tmp_path, dl, as_of=as_of, now=NOW + dt.timedelta(days=3))
    assert set(dl.tickers_requested) == EXPECTED_UNIVERSE


def test_download_exception_never_raises(cfg, tmp_path):
    panel = fetch(cfg, tmp_path, FakeDownloader(fail=ConnectionError("offline")))

    assert set(panel.unavailable) == EXPECTED_UNIVERSE
    assert all("offline" in r for r in panel.unavailable.values())
    assert panel.adj_close.empty and panel.volume.empty


def test_missing_holding_is_reported_not_raised(cfg, tmp_path):
    # The adapter reports; data_quality_router (§11.1) decides to refetch/abort.
    panel = fetch(cfg, tmp_path, FakeDownloader(missing={"NVDA"}))
    assert "NVDA" in panel.unavailable
    assert "NVDA" not in panel.adj_close.columns
    assert "NVDA" in panel.portfolio_tickers


def test_last_data_date_is_stalest_holding(cfg, tmp_path):
    dl = FakeDownloader(ends={"JPM": dt.date(2026, 11, 20), "GOOGL": dt.date(2026, 11, 2)})
    panel = fetch(cfg, tmp_path, dl)
    # A lagging holding sets last_data_date; a lagging context ticker doesn't.
    assert panel.last_data_date == dt.date(2026, 11, 20)
    assert panel.adj_close.index.max() == pd.Timestamp("2026-11-27")
    assert panel.adj_close["JPM"].last_valid_index() == pd.Timestamp("2026-11-20")


def test_corrupt_cache_file_is_a_miss(cfg, tmp_path):
    fetch(cfg, tmp_path, FakeDownloader())
    md.cache_path(tmp_path, "XOM").write_bytes(b"not parquet")
    dl = FakeDownloader()
    panel = fetch(cfg, tmp_path, dl, now=NOW + dt.timedelta(hours=1))
    assert dl.tickers_requested == ["XOM"]
    assert "XOM" in panel.adj_close.columns


@pytest.mark.parametrize(
    "last, as_of, behind",
    [
        ("2026-11-27", "2026-11-27", 0),  # same day
        ("2026-11-27", "2026-11-30", 1),  # Fri → Mon
        ("2026-11-25", "2026-11-30", 3),  # Wed → Mon: still fresh at lag 3
        ("2026-11-24", "2026-11-30", 4),  # Tue → Mon: stale at lag 3
    ],
)
def test_business_days_behind(last, as_of, behind):
    last, as_of = dt.date.fromisoformat(last), dt.date.fromisoformat(as_of)
    assert md.business_days_behind(last, as_of) == behind
    assert md.is_stale(last, as_of, 3) == (behind > 3)


# --------------------------------------------------------------------------
# Unfinished trading day (live runs drop today's bar until the US close)
# --------------------------------------------------------------------------

FRI = dt.date(2026, 12, 4)
THU = dt.date(2026, 12, 3)
FRI_MIDDAY = dt.datetime(2026, 12, 4, 17, 0, tzinfo=TZ)  # 12:00 New York (EST)
FRI_AFTER_CLOSE = dt.datetime(2026, 12, 4, 21, 30, tzinfo=TZ)  # 16:30 New York


def test_live_run_drops_unfinished_trading_day(cfg, tmp_path):
    # Midday Friday the source already has a Friday row: an intraday snapshot.
    panel = fetch(cfg, tmp_path, FakeDownloader(last_date=FRI), now=FRI_MIDDAY)

    assert panel.as_of == FRI
    assert panel.adj_close.index.max() == pd.Timestamp(THU)
    assert panel.volume.index.max() == pd.Timestamp(THU)
    assert panel.last_data_date == THU
    assert len(panel.adj_close) == md.required_rows(cfg)  # window still full
    assert not md.is_stale(panel.last_data_date, panel.as_of, 3)
    # The partial bar never reaches the cache either.
    assert md.read_cache(tmp_path, "AAPL").data.index.max() == pd.Timestamp(THU)

    # After the close, the cache from midday is refetched and Friday appears.
    dl = FakeDownloader(last_date=FRI)
    after = fetch(cfg, tmp_path, dl, now=FRI_AFTER_CLOSE)
    assert set(dl.tickers_requested) == EXPECTED_UNIVERSE
    assert after.adj_close.index.max() == pd.Timestamp(FRI)
    assert after.last_data_date == FRI

    # And that post-close cache is served for the rest of the evening.
    later = FakeDownloader(last_date=FRI)
    fetch(cfg, tmp_path, later, now=FRI_AFTER_CLOSE + dt.timedelta(hours=2))
    assert later.calls == []


def test_unfinished_day_uses_new_york_time_not_local(cfg, tmp_path):
    # 01:00 Saturday in India is 14:30 Friday in New York: Friday is unfinished.
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    now = dt.datetime(2026, 12, 5, 1, 0, tzinfo=ist)
    panel = fetch(cfg, tmp_path, FakeDownloader(last_date=FRI), now=now)

    assert panel.as_of == dt.date(2026, 12, 5)  # local "today"
    assert panel.adj_close.index.max() == pd.Timestamp(THU)


def test_historical_cache_from_unfinished_day_is_not_trusted(cfg, tmp_path):
    # Fetched at 01:00 Saturday IST (14:30 Friday New York), then a historical
    # run for Friday a week later. The fetch's local date is after as_of, but
    # it never held Friday's final bar, so it must not count as covering it.
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    fetched = dt.datetime(2026, 12, 5, 1, 0, tzinfo=ist)
    fetch(cfg, tmp_path, FakeDownloader(last_date=FRI), now=fetched)
    assert md.read_cache(tmp_path, "AAPL").requested_end == THU

    dl = FakeDownloader(last_date=FRI)
    panel = fetch(cfg, tmp_path, dl, as_of=FRI, now=fetched + dt.timedelta(days=7))
    assert set(dl.tickers_requested) == EXPECTED_UNIVERSE
    assert panel.adj_close.index.max() == pd.Timestamp(FRI)


@pytest.mark.parametrize(
    "now, expected",
    [
        (dt.datetime(2026, 12, 4, 20, 59, tzinfo=TZ), THU),  # Fri 15:59 EST
        (dt.datetime(2026, 12, 4, 21, 0, tzinfo=TZ), FRI),  # Fri 16:00 EST
        (dt.datetime(2026, 12, 5, 15, 0, tzinfo=TZ), FRI),  # Saturday
        (dt.datetime(2026, 12, 7, 14, 0, tzinfo=TZ), FRI),  # Mon 09:00 EST
        (dt.datetime(2026, 7, 15, 19, 30, tzinfo=TZ), dt.date(2026, 7, 14)),  # 15:30 EDT
        (dt.datetime(2026, 7, 15, 20, 30, tzinfo=TZ), dt.date(2026, 7, 15)),  # 16:30 EDT
    ],
)
def test_last_complete_session(now, expected):
    assert md.last_complete_session(now) == expected
