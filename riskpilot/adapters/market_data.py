"""Market data adapter: yfinance + per-ticker parquet cache → `MarketPanel`.

Design §10.0. The panel covers the full two-tier universe
(holdings ∪ {benchmark} ∪ sector ETFs ∪ peers, resolved by the config loader)
and carries both adjusted close and volume.

Rules this module owns:

- **Window.** ``lookback_days + backtest_window + 1`` trading-day rows ending at
  ``as_of``: the lookback window, the backtest's warm-up estimation window
  before it, and one extra price row that the first log return consumes.
- **Point in time.** No row is dated after ``as_of`` (default: today). Every
  date rule is measured from ``as_of``; only the live-run fetch-age rule reads
  the clock, because that rule is about the fetch, not the data.
- **Completed sessions only.** A bar is final once the US regular session has
  closed (16:00 America/New_York). Until then today's row is an intraday
  snapshot, so it is dropped before caching and before assembly; see
  `last_complete_session`. A live cache fetched before the latest close is
  invalid, so the final bar is picked up on the first run after the close.
- **Cache TTL.** Live runs (``as_of`` is today): a ticker's cache is invalid
  when the fetch is older than ``cache.max_age_hours`` or its last data date is
  more than ``cache.max_data_lag_business_days`` behind ``as_of``. Historical
  runs: the cache is valid when its fetch covered the whole window ending at
  ``as_of`` and happened after ``as_of`` (so that day's bar was final).
- **Never raise on data.** A ticker that fails to download or has no rows on
  or before ``as_of`` is left out of the frames and recorded in
  ``unavailable``. That is graceful degradation for context tickers; for a
  holding it is the signal ``data_quality_router`` uses to refetch or abort.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from riskpilot.adapters.config_loader import RiskPilotConfig
from riskpilot.models import MarketPanel

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"
COLUMNS = ("adj_close", "volume")
_META_KEY = b"riskpilot.cache"
_CACHE_SCHEMA = 1

MARKET_TZ = ZoneInfo("America/New_York")
MARKET_CLOSE = dt.time(16, 0)  # regular-session close. Early-close days (13:00)
# are treated as closing at 16:00: conservative, the bar just waits 3h longer.

Downloader = Callable[[list[str], dt.date, dt.date], Mapping[str, pd.DataFrame]]
"""``(tickers, start, end)`` → ``{ticker: frame}``, both dates inclusive.

Each frame has a date index and ``adj_close`` and ``volume`` columns. A ticker
that failed is simply absent from the mapping. The downloader may also raise;
the adapter then marks every ticker in that batch unavailable.
"""

Clock = Callable[[], dt.datetime]


def _local_now() -> dt.datetime:
    return dt.datetime.now().astimezone()


# --------------------------------------------------------------------------
# Date rules (shared with data_quality_router, §11.1)
# --------------------------------------------------------------------------


def business_days_behind(last_data_date: dt.date, as_of: dt.date) -> int:
    """Weekdays in ``[last_data_date, as_of)``: 0 if data is dated ``as_of``.

    A Friday close read on Monday is 1 behind. Exchange holidays are not
    modelled; the lag threshold absorbs them.
    """
    if last_data_date >= as_of:
        return 0
    return int(np.busday_count(last_data_date, as_of))


def is_stale(last_data_date: dt.date, as_of: dt.date, max_lag_business_days: int) -> bool:
    """True when the last data date is more than the allowed lag behind ``as_of``."""
    return business_days_behind(last_data_date, as_of) > max_lag_business_days


def last_complete_session(now: dt.datetime) -> dt.date:
    """The latest weekday whose US regular session had closed by ``now``.

    Measured in New York time, whatever the caller's timezone: at 01:00 IST on
    Saturday it is still Friday 14:30 in New York, so Friday's bar is
    unfinished and this returns Thursday. A naive ``now`` is taken as local
    time. Exchange holidays are not modelled; a holiday simply has no row.
    """
    ny = _aware(now).astimezone(MARKET_TZ)
    day = ny.date()
    if ny.time() < MARKET_CLOSE:
        day -= dt.timedelta(days=1)
    while day.weekday() >= 5:  # Sat/Sun → Friday
        day -= dt.timedelta(days=1)
    return day


def session_close(day: dt.date) -> dt.datetime:
    """When ``day``'s regular session closes (16:00 New York, tz-aware)."""
    return dt.datetime.combine(day, MARKET_CLOSE, tzinfo=MARKET_TZ)


def required_rows(cfg: RiskPilotConfig) -> int:
    """Price rows in the panel: lookback + backtest warm-up + 1 for the first return."""
    return cfg.portfolio.lookback_days + cfg.thresholds.backtest_window + 1


def window_start(as_of: dt.date, n_rows: int) -> dt.date:
    """A calendar start date that yields at least ``n_rows`` trading days to ``as_of``.

    ~250 trading days per 365 calendar days, plus a month of margin for
    holidays and exchange closures.
    """
    return as_of - dt.timedelta(days=math.ceil(n_rows * 365 / 250) + 30)


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CacheEntry:
    data: pd.DataFrame  # date index; adj_close, volume
    fetched_at: dt.datetime
    requested_start: dt.date
    requested_end: dt.date
    last_data_date: dt.date


def cache_path(cache_dir: Path, ticker: str) -> Path:
    return Path(cache_dir) / f"{re.sub(r'[^A-Za-z0-9._-]', '_', ticker)}.parquet"


def read_cache(cache_dir: Path, ticker: str) -> CacheEntry | None:
    path = cache_path(cache_dir, ticker)
    if not path.exists():
        return None
    try:
        table = pq.read_table(path)
        meta = json.loads((table.schema.metadata or {})[_META_KEY])
        if meta.get("schema") != _CACHE_SCHEMA:
            return None
        return CacheEntry(
            data=_normalize(table.to_pandas()),
            fetched_at=dt.datetime.fromisoformat(meta["fetched_at"]),
            requested_start=dt.date.fromisoformat(meta["requested_start"]),
            requested_end=dt.date.fromisoformat(meta["requested_end"]),
            last_data_date=dt.date.fromisoformat(meta["last_data_date"]),
        )
    except Exception as e:  # corrupt or foreign file: treat as a miss
        logger.warning("ignoring unreadable cache file %s: %s", path, e)
        return None


def write_cache(cache_dir: Path, ticker: str, entry: CacheEntry) -> None:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(entry.data, preserve_index=True)
    meta = dict(table.schema.metadata or {})
    meta[_META_KEY] = json.dumps(
        {
            "schema": _CACHE_SCHEMA,
            "ticker": ticker,
            "fetched_at": entry.fetched_at.isoformat(),
            "requested_start": entry.requested_start.isoformat(),
            "requested_end": entry.requested_end.isoformat(),
            "last_data_date": entry.last_data_date.isoformat(),
        }
    ).encode()
    path = cache_path(cache_dir, ticker)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table.replace_schema_metadata(meta), tmp)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written cache


def cache_invalid_reason(
    entry: CacheEntry,
    *,
    as_of: dt.date,
    needed_start: dt.date,
    live: bool,
    now: dt.datetime,
    max_age_hours: float,
    max_lag_business_days: int,
) -> str | None:
    """Why this cache entry can't serve the window ending at ``as_of`` (None = valid)."""
    if entry.requested_start > needed_start:
        return f"cache starts {entry.requested_start}, window needs {needed_start}"
    if live:
        age = now - entry.fetched_at
        if age > dt.timedelta(hours=max_age_hours):
            return f"fetched {age} ago (> {max_age_hours}h)"
        latest = last_complete_session(now)
        if _aware(entry.fetched_at) < session_close(latest):
            return f"fetched before the {latest} close; that session's final bar is missing"
        lag = business_days_behind(entry.last_data_date, as_of)
        if lag > max_lag_business_days:
            return (
                f"last data {entry.last_data_date} is {lag} business days behind "
                f"as_of {as_of} (> {max_lag_business_days})"
            )
        return None
    if entry.requested_end < as_of:
        return f"cache ends {entry.requested_end}, before as_of {as_of}"
    if entry.fetched_at.date() <= as_of:
        return f"fetched {entry.fetched_at.date()}, not after as_of {as_of}"
    return None


# --------------------------------------------------------------------------
# yfinance
# --------------------------------------------------------------------------


def yfinance_downloader(
    tickers: list[str], start: dt.date, end: dt.date
) -> dict[str, pd.DataFrame]:
    """Batch download adjusted close + volume. Failed tickers are omitted."""
    import yfinance as yf

    raw = yf.download(
        list(tickers),
        start=start.isoformat(),
        end=(end + dt.timedelta(days=1)).isoformat(),  # yfinance's end is exclusive
        auto_adjust=False,
        actions=False,
        group_by="ticker",
        multi_level_index=True,
        progress=False,
        threads=True,
    )
    out: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out
    present = set(raw.columns.get_level_values(0))
    for t in tickers:
        if t not in present:
            continue
        sub = raw[t]
        if "Adj Close" not in sub.columns or "Volume" not in sub.columns:
            continue
        frame = pd.DataFrame({"adj_close": sub["Adj Close"], "volume": sub["Volume"]})
        frame = frame.dropna(subset=["adj_close"])
        if not frame.empty:
            out[t] = frame
    return out


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def fetch_panel(
    cfg: RiskPilotConfig,
    *,
    as_of: dt.date | None = None,
    refresh: bool = False,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    downloader: Downloader = yfinance_downloader,
    clock: Clock = _local_now,
) -> MarketPanel:
    """Build the point-in-time `MarketPanel` for the config's full universe.

    ``as_of`` defaults to ``cfg.portfolio.as_of``, then to today.
    ``refresh=True`` bypasses the cache (the router's single refetch, §11.1).
    Never raises on missing data; see ``MarketPanel.unavailable``.
    """
    now = clock()
    as_of = as_of or cfg.portfolio.as_of or now.date()
    live = as_of >= now.date()
    # Rows after this date are intraday snapshots, not final bars.
    complete = last_complete_session(now)
    cache_dir = Path(cache_dir)
    cache_cfg = cfg.thresholds.cache
    n_rows = required_rows(cfg)
    needed_start = window_start(as_of, n_rows)
    universe = list(cfg.universe)

    frames: dict[str, pd.DataFrame] = {}
    fetched_at: dict[str, dt.datetime] = {}
    unavailable: dict[str, str] = {}
    to_fetch: dict[tuple[dt.date, dt.date], list[str]] = {}

    for ticker in universe:
        entry = read_cache(cache_dir, ticker)
        if entry is not None and not refresh:
            reason = cache_invalid_reason(
                entry,
                as_of=as_of,
                needed_start=needed_start,
                live=live,
                now=now,
                max_age_hours=cache_cfg.max_age_hours,
                max_lag_business_days=cache_cfg.max_data_lag_business_days,
            )
            if reason is None:
                logger.info(
                    "cache hit %s: fetched %s ago, last data %s",
                    ticker,
                    now - entry.fetched_at,
                    entry.last_data_date,
                )
                frames[ticker] = entry.data
                fetched_at[ticker] = entry.fetched_at
                continue
            logger.info("cache invalid for %s: %s", ticker, reason)
        # Extend over any range already cached, so live and historical runs
        # don't keep evicting each other's history.
        start, end = needed_start, as_of
        if entry is not None:
            start = min(start, entry.requested_start)
            end = max(end, entry.requested_end)
        to_fetch.setdefault((start, end), []).append(ticker)

    for (start, end), batch in to_fetch.items():
        try:
            downloaded = downloader(batch, start, end)
        except Exception as e:
            logger.warning("download failed for %s: %s", batch, e)
            for t in batch:
                unavailable[t] = f"download failed: {type(e).__name__}: {e}"
            continue
        for t in batch:
            frame = _validated(downloaded.get(t))
            if frame is None:
                unavailable[t] = "no data returned by the data source"
                continue
            # Never cache an unfinished session: after the close it would be
            # served as if it were the final bar.
            frame = frame.loc[frame.index <= pd.Timestamp(complete)]
            if frame.empty:
                unavailable[t] = f"no completed-session data on or before {complete}"
                continue
            entry = CacheEntry(
                data=frame,
                fetched_at=now,
                requested_start=start,
                # Only completed sessions are final, so that is all this
                # fetch covers (the historical-cache rule checks this).
                requested_end=min(end, complete),
                last_data_date=frame.index[-1].date(),
            )
            try:
                write_cache(cache_dir, t, entry)
            except Exception as e:  # a cache failure must not fail the run
                logger.warning("could not write cache for %s: %s", t, e)
            frames[t] = frame
            fetched_at[t] = now

    cutoff = min(as_of, complete)
    adj_close, volume = _assemble(frames, universe, cutoff, n_rows)
    for t in list(frames):
        if t not in adj_close.columns:
            unavailable[t] = f"no completed-session data on or before {cutoff}"

    holdings = [t for t in cfg.portfolio_tickers if t in adj_close.columns]
    return MarketPanel(
        adj_close=adj_close,
        volume=volume,
        portfolio_tickers=list(cfg.portfolio_tickers),
        context_tickers=list(cfg.context_tickers),
        as_of=as_of,
        fetched_at=min((fetched_at[t] for t in adj_close.columns), default=now),
        last_data_date=_last_data_date(adj_close, holdings),
        unavailable={t: unavailable[t] for t in universe if t in unavailable},
    )


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _aware(t: dt.datetime) -> dt.datetime:
    """Naive datetimes are local time; make them comparable with aware ones."""
    return t if t.tzinfo is not None else t.astimezone()


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(frame.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    frame = frame.copy()
    frame.index = idx.normalize().rename("date")
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame.astype({c: "float64" for c in COLUMNS})


def _validated(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    if frame is None or not set(COLUMNS) <= set(frame.columns):
        return None
    frame = _normalize(frame[list(COLUMNS)]).dropna(subset=["adj_close"])
    return frame if not frame.empty else None


def _assemble(
    frames: Mapping[str, pd.DataFrame], universe: Iterable[str], as_of: dt.date, n_rows: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide [dates × tickers] frames: rows ≤ ``as_of``, last n_rows dates, universe order.

    ``fetch_panel`` passes the earlier of ``as_of`` and the last completed session.
    """
    cutoff = pd.Timestamp(as_of)
    cols = [t for t in universe if t in frames]
    if not cols:
        empty = pd.DataFrame(index=pd.DatetimeIndex([], name="date"), dtype="float64")
        return empty, empty.copy()
    adj = pd.DataFrame({t: frames[t]["adj_close"] for t in cols})
    vol = pd.DataFrame({t: frames[t]["volume"] for t in cols})
    adj = adj.loc[adj.index <= cutoff].sort_index().iloc[-n_rows:]
    vol = vol.reindex(adj.index)
    keep = [t for t in cols if adj[t].notna().any()]
    adj, vol = adj[keep], vol[keep]
    adj.index.name = vol.index.name = "date"
    return adj, vol


def _last_data_date(adj_close: pd.DataFrame, holdings: list[str]) -> dt.date:
    """The stalest holding's last priced date: what §11.1's staleness rule checks.

    Falls back to the latest date of any ticker when no holding is present,
    and to ``date.min`` for an empty panel.
    """
    cols = holdings or list(adj_close.columns)
    lasts = [adj_close[t].last_valid_index() for t in cols]
    lasts = [d for d in lasts if d is not None]
    if not lasts:
        return dt.date.min
    return (min(lasts) if holdings else max(lasts)).date()
