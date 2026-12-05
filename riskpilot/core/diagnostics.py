"""Diagnostic tools for the Risk Investigator (Design §12.0).

Pure: no I/O, no LLM. Each tool answers one question about one ticker and
returns a `ToolCall`: ``result_summary`` for the LLM to read, and
``result_values`` holding the figures the guardrail verifies citations
against.

**Two kinds of argument.** Every tool signature is split by the ``*``:

- *LLM arguments*, before it: only ``ticker``, ``date`` and ``window``. These
  are what the Investigator chooses, what ``ToolCall.args`` records, and what
  the no-repeat signature is built from.
- *Context*, keyword-only after it: ``panel``, ``returns``, ``backtest``,
  ``peers`` and ``benchmark``. These come from ``InvestigationState`` (the
  ``Send`` payload, §12.0 "Runtime fan-out"), never from the LLM.

`TOOLS` reads the split off each signature, and `call_tool` is the
dispatcher's entry point: it checks the LLM's arguments against it, refuses
any that name a context key, and injects the context from state.

**Never raise.** A failure comes back as a `ToolCall` with ``error`` set to a
code and ``result_values == {"error": code, "message": ...}``. A failed tool
is evidence too, and must not end the investigation. Codes:
``bad_args`` (the LLM's arguments), ``unknown_tool``, ``context_unavailable``
(state lacks what the tool needs: a dispatch bug), ``data_unavailable``,
``no_peer_group``, ``peer_data_unavailable``, ``insufficient_data``, and
``internal_error`` for anything unexpected.

**Dates.** A ``date`` resolves to the last row on or before it, so a weekend
or holiday snaps to the session before; the resolved date is reported as
``result_values["date"]``. A date before the data or more than
``MAX_DATE_SNAP_DAYS`` past the last row is ``bad_args``. Returns-based tools
use the ticker's valid returns, so a day the ticker didn't trade snaps back
too; panel-based tools use the panel's calendar, so that day is visible.

**Windows** are trading rows, ``MIN_WINDOW``–``MAX_WINDOW``. A window without
a date ends on the last row (the run's ``as_of`` session).

**Baselines.** "Elevated" compares a rolling vol to the median of the same
rolling vol over the ``BASELINE_DAYS`` rows *before the window starts*, so
the spike under investigation is never part of its own baseline.

**Historical analogs: what "pattern" means.** The pattern is the ticker's
``window``-day path ending on ``date``, summarized by two features: the
cumulative log return over those days, and the log of their annualized
realized vol. Each feature is standardized by its mean and std over the
ticker's history up to ``date``. Candidates are earlier windows whose
``OUTCOME_DAYS``-day aftermath ends before the pattern's window starts, so
every outcome was already known at ``date`` and nothing after it is read.
The ``N_ANALOGS`` nearest by Euclidean distance are taken greedily, skipping
any that overlap an already chosen analog. The outcome of each is the
annualized vol over the ``OUTCOME_DAYS`` after it.

Decision thresholds (``ELEVATED_RATIO`` and the rest) are constants here,
documented in §12.0. Each flag ships with the raw figures behind it, so the
LLM can see how near the line a value is.
"""

from __future__ import annotations

import datetime as dt
import functools
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from riskpilot.models import MarketPanel, ToolCall

__all__ = [
    "CONTEXT_KEYS",
    "TOOLS",
    "ToolSpec",
    "call_tool",
    "compare_to_benchmark",
    "check_peer_correlation",
    "recompute_vol",
    "check_volume_profile",
    "find_historical_analogs",
    "decompose_drawdown",
    "check_breach_clustering",
    "check_data_integrity",
]

TRADING_DAYS_PER_YEAR = 252

CONTEXT_KEYS = ("panel", "returns", "backtest", "peers", "benchmark")

MIN_WINDOW, MAX_WINDOW = 5, 250
MAX_DATE_SNAP_DAYS = 4  # a long weekend; further past the last row is an error

VOL_WINDOW = 20  # compare_to_benchmark's vol, the snapshot's vol_20d
RECOMPUTE_WINDOWS = (10, 20, 60)  # recompute_vol's fixed windows
BASELINE_DAYS = 250  # about a trading year before the window
MIN_BASELINE = 60  # fewer baseline values → insufficient_data
ELEVATED_RATIO = 1.5  # vol ≥ 1.5× its baseline median is "elevated"
CORR_BREAKDOWN_DROP = 0.3  # mean peer correlation down this much → breakdown
VOLUME_AVG_DAYS = 20
MIN_VOLUME_DAYS = 10  # valid days needed in the volume average
VOLUME_CONFIRM_RATIO = 1.5  # volume ≥ 1.5× its 20-day average confirms
N_ANALOGS = 3
OUTCOME_DAYS = 20  # the horizon after each analog
SHOCK_SHARE = 0.5  # worst day ≥ half the drawdown's log decline → "shock"
RECENT_BREACH_DAYS = 20
INTEGRITY_HALF_WIDTH = 10  # check_data_integrity scans ±10 rows
REPEATED_PRICE_SUSPECT = 2  # repeated closes at or above this → suspect


# --------------------------------------------------------------------------
# Errors and the tool wrapper
# --------------------------------------------------------------------------


class ToolError(Exception):
    """An expected failure, turned into an error `ToolCall` by the wrapper."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _error_call(tool: str, args: dict, code: str, message: str) -> ToolCall:
    return ToolCall(
        tool=tool,
        args=args,
        result_summary=f"{tool} could not run: {message}",
        result_values={"error": code, "message": message},
        changed_hypothesis=None,
        error=code,
    )


@dataclass(frozen=True)
class ToolSpec:
    name: str
    fn: Callable[..., ToolCall]
    llm_args: tuple[str, ...]  # what the LLM supplies
    context: tuple[str, ...]  # what the dispatcher injects from state
    description: str  # the docstring's first paragraph, for the tool schema


TOOLS: dict[str, ToolSpec] = {}


def _tool(fn: Callable[..., tuple[str, dict]]) -> Callable[..., ToolCall]:
    """Register ``fn`` and wrap it so it returns a `ToolCall` and never raises.

    ``fn`` returns ``(summary, values)`` or raises `ToolError`.
    """
    name = fn.__name__
    sig = inspect.signature(fn)
    llm_args = tuple(n for n, p in sig.parameters.items() if p.kind is p.POSITIONAL_OR_KEYWORD)
    context = tuple(n for n, p in sig.parameters.items() if p.kind is p.KEYWORD_ONLY)
    assert set(llm_args) <= {"ticker", "date", "window"}, name
    assert set(context) <= set(CONTEXT_KEYS), name

    @functools.wraps(fn)
    def wrapper(*args, **kwargs) -> ToolCall:
        call_args = {k: v for k, v in zip(llm_args, args)}
        call_args.update({k: v for k, v in kwargs.items() if k in llm_args})
        try:
            bound = sig.bind(*args, **kwargs)
        except TypeError as e:
            return _error_call(name, call_args, "bad_args", str(e))
        try:
            summary, values = fn(*bound.args, **bound.kwargs)
        except ToolError as e:
            return _error_call(name, call_args, e.code, e.message)
        except Exception as e:  # never raise: an unexpected failure is evidence too
            return _error_call(name, call_args, "internal_error", f"{type(e).__name__}: {e}")
        return ToolCall(
            tool=name,
            args=call_args,
            result_summary=summary,
            result_values=values,
            changed_hypothesis=None,
            error=None,
        )

    description = inspect.cleandoc(fn.__doc__ or "").split("\n\n")[0].replace("\n", " ")
    TOOLS[name] = ToolSpec(name, wrapper, llm_args, context, description)
    return wrapper


def call_tool(name: str, args: Any, state: Mapping[str, Any]) -> ToolCall:
    """Run tool ``name`` with the LLM's ``args`` and context from ``state``.

    ``state`` is an ``InvestigationState`` (or the ``Send`` payload that seeds
    one). Never raises: an unknown tool, a missing or unexpected argument, or
    context missing from ``state`` gives an error `ToolCall`.
    """
    raw = dict(args) if isinstance(args, Mapping) else {}
    spec = TOOLS.get(name)
    if spec is None:
        return _error_call(
            str(name), raw, "unknown_tool", f"no tool named {name!r}; tools: {', '.join(TOOLS)}"
        )
    takes = ", ".join(spec.llm_args)
    if not isinstance(args, Mapping):
        return _error_call(name, raw, "bad_args", f"arguments must be an object with {takes}")
    unexpected = sorted(set(raw) - set(spec.llm_args))
    missing = [a for a in spec.llm_args if a not in raw]
    if unexpected or missing:
        problems = []
        if unexpected:
            problems.append(f"unexpected {', '.join(unexpected)}")
        if missing:
            problems.append(f"missing {', '.join(missing)}")
        return _error_call(name, raw, "bad_args", f"{'; '.join(problems)}; {name} takes {takes}")
    absent = [k for k in spec.context if state.get(k) is None]
    if absent:
        return _error_call(
            name, raw, "context_unavailable", f"investigation state has no {', '.join(absent)}"
        )
    return spec.fn(**raw, **{k: state[k] for k in spec.context})


# --------------------------------------------------------------------------
# Argument and data helpers
# --------------------------------------------------------------------------


def _ticker(ticker: Any) -> str:
    if not isinstance(ticker, str) or not ticker.strip():
        raise ToolError("bad_args", f"ticker must be a symbol string, got {ticker!r}")
    return ticker.strip().upper()


def _date(value: Any) -> pd.Timestamp:
    if not isinstance(value, (str, dt.date)):
        raise ToolError("bad_args", f"date must be YYYY-MM-DD, got {value!r}")
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        raise ToolError("bad_args", f"date must be YYYY-MM-DD, got {value!r}") from None
    if ts is pd.NaT or pd.isna(ts):
        raise ToolError("bad_args", f"date must be YYYY-MM-DD, got {value!r}")
    return ts.tz_localize(None).normalize() if ts.tzinfo else ts.normalize()


def _window(value: Any) -> int:
    if isinstance(value, bool):
        w = None
    elif isinstance(value, int):
        w = value
    elif isinstance(value, float) and value.is_integer():
        w = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        w = int(value.strip())
    else:
        w = None
    if w is None or not MIN_WINDOW <= w <= MAX_WINDOW:
        raise ToolError(
            "bad_args", f"window must be a whole number of days, {MIN_WINDOW}–{MAX_WINDOW}, got {value!r}"
        )
    return w


def _locate(index: pd.Index, when: pd.Timestamp) -> int:
    """Position of the last row on or before ``when``."""
    if len(index) == 0 or when < index[0]:
        raise ToolError("bad_args", f"{when.date()} is before the data starts")
    if when > index[-1] + pd.Timedelta(days=MAX_DATE_SNAP_DAYS):
        raise ToolError(
            "bad_args", f"{when.date()} is after the last data row ({index[-1].date()})"
        )
    return int(index.searchsorted(when, side="right")) - 1


def _frame(value: Any, what: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise ToolError("context_unavailable", f"{what} are not available")
    return value


def _panel(value: Any) -> MarketPanel:
    if not isinstance(value, MarketPanel):
        raise ToolError("context_unavailable", "the market panel is not available")
    return value


def _unavailable(ticker: str, what: str, panel: MarketPanel | None = None) -> ToolError:
    reason = panel.unavailable.get(ticker) if panel is not None else None
    return ToolError("data_unavailable", f"no {what} for {ticker}" + (f" ({reason})" if reason else ""))


def _series(frame: pd.DataFrame, ticker: str, what: str, panel: MarketPanel | None = None):
    """The ticker's valid values, or ``data_unavailable``."""
    if ticker not in frame.columns:
        raise _unavailable(ticker, what, panel)
    s = frame[ticker].dropna()
    if s.empty:
        raise _unavailable(ticker, what, panel)
    return s


def _num(x: Any, what: str) -> float:
    x = float(x)
    if not math.isfinite(x):
        raise ToolError("insufficient_data", f"not enough data to compute {what}")
    return x


def _iso(ts) -> str:
    return pd.Timestamp(ts).date().isoformat()


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _spct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def _rolling_vol(r: pd.Series, window: int) -> pd.Series:
    return r.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def _vol_vs_baseline(r: pd.Series, pos: int, window: int, what: str) -> tuple[float, float]:
    """(vol of the ``window`` rows ending at ``pos``, median of that rolling vol
    over the ``BASELINE_DAYS`` rows before the window starts)."""
    if pos + 1 < window:
        raise ToolError("insufficient_data", f"fewer than {window} returns up to the date for {what}")
    rv = _rolling_vol(r, window)
    current = _num(rv.iloc[pos], f"{what} {window}-day vol")
    end = pos - window + 1  # first row of the current window
    base = rv.iloc[max(0, end - BASELINE_DAYS) : end].dropna()
    if len(base) < MIN_BASELINE:
        raise ToolError(
            "insufficient_data",
            f"only {len(base)} baseline values for {what} {window}-day vol (< {MIN_BASELINE})",
        )
    return current, _num(base.median(), f"{what} baseline vol")


# --------------------------------------------------------------------------
# The eight tools
# --------------------------------------------------------------------------


@_tool
def compare_to_benchmark(ticker, date, *, returns, benchmark):
    """Idiosyncratic or market-wide? Compares the ticker's 20-day vol on the
    date with the benchmark's, and says whether the benchmark's own vol was
    elevated against its baseline.

    Returns ticker_vol, benchmark_vol, ratio, benchmark_baseline_vol,
    benchmark_elevated, ticker_return, benchmark_return.
    """
    t = _ticker(ticker)
    when = _date(date)
    returns = _frame(returns, "returns")
    if not isinstance(benchmark, str) or not benchmark.strip():
        raise ToolError("context_unavailable", "no benchmark configured")
    b = benchmark.strip().upper()
    if t == b:
        raise ToolError("bad_args", f"{t} is the benchmark itself")
    rt = _series(returns, t, "return data")
    if b not in returns.columns or returns[b].dropna().empty:
        raise ToolError("data_unavailable", f"benchmark data unavailable: no returns for {b}")
    rb = returns[b].dropna()

    pos_t = _locate(rt.index, when)
    pos_b = _locate(rb.index, rt.index[pos_t])
    if pos_t + 1 < VOL_WINDOW:
        raise ToolError("insufficient_data", f"fewer than {VOL_WINDOW} returns for {t} up to the date")
    tv = _num(_rolling_vol(rt, VOL_WINDOW).iloc[pos_t], f"{t} vol")
    bv, base = _vol_vs_baseline(rb, pos_b, VOL_WINDOW, b)
    if bv == 0:
        raise ToolError("insufficient_data", f"{b} vol is zero over the window")
    ratio = tv / bv
    elevated = bv >= ELEVATED_RATIO * base
    tr, br = float(rt.iloc[pos_t]), float(rb.iloc[pos_b])
    d = _iso(rt.index[pos_t])

    summary = (
        f"On {d}, {t} 20-day vol {_pct(tv)} vs {b} {_pct(bv)} (ratio {ratio:.2f}). "
        f"{b} vol {'IS' if elevated else 'is NOT'} elevated: {_pct(bv)} vs baseline "
        f"{_pct(base)}. Same-day returns: {t} {_spct(tr)}, {b} {_spct(br)}."
    )
    values = {
        "date": d,
        "benchmark": b,
        "ticker_vol": tv,
        "benchmark_vol": bv,
        "ratio": ratio,
        "benchmark_baseline_vol": base,
        "benchmark_elevated": bool(elevated),
        "ticker_return": tr,
        "benchmark_return": br,
    }
    return summary, values


@_tool
def check_peer_correlation(ticker, window, *, returns, peers):
    """Did the ticker's correlation with its sector peers break down, or did
    they move together? Mean correlation over the last `window` days vs the
    year before.

    Returns corr_current, corr_baseline, delta, breakdown, peers_used,
    peers_missing, and per-peer correlations.
    """
    t = _ticker(ticker)
    w = _window(window)
    returns = _frame(returns, "returns")
    if peers is None:
        raise ToolError("context_unavailable", "the peer list is not available")
    peer_list = [p.strip().upper() for p in peers if isinstance(p, str) and p.strip()]
    peer_list = [p for p in dict.fromkeys(peer_list) if p != t]
    if not peer_list:
        raise ToolError("no_peer_group", f"no peer group configured for {t}")
    _series(returns, t, "return data")

    rows = len(returns)
    current = returns.iloc[max(0, rows - w) :]
    baseline = returns.iloc[max(0, rows - w - BASELINE_DAYS) : max(0, rows - w)]
    used, missing, cur_c, base_c = [], [], [], []
    for p in peer_list:
        if p not in returns.columns:
            missing.append(p)
            continue
        c = current[[t, p]].dropna()
        bl = baseline[[t, p]].dropna()
        if len(c) < max(MIN_WINDOW, w // 2) or len(bl) < MIN_BASELINE:
            missing.append(p)
            continue
        cc, bc = c[t].corr(c[p]), bl[t].corr(bl[p])
        if not (math.isfinite(cc) and math.isfinite(bc)):
            missing.append(p)
            continue
        used.append(p)
        cur_c.append(float(cc))
        base_c.append(float(bc))
    if not used:
        raise ToolError(
            "peer_data_unavailable", f"peer data unavailable for {t}: {', '.join(missing)}"
        )

    corr_now, corr_base = float(np.mean(cur_c)), float(np.mean(base_c))
    delta = corr_now - corr_base
    breakdown = delta <= -CORR_BREAKDOWN_DROP
    end = _iso(returns.index[-1])
    summary = (
        f"{t} mean {w}-day correlation with {', '.join(used)} to {end}: {corr_now:.2f} "
        f"vs {corr_base:.2f} over the prior year (delta {delta:+.2f}); "
        + ("correlation BROKE DOWN." if breakdown else "no breakdown.")
        + (f" Peer data unavailable: {', '.join(missing)}." if missing else "")
    )
    values = {
        "window": w,
        "end_date": end,
        "corr_current": corr_now,
        "corr_baseline": corr_base,
        "delta": delta,
        "breakdown": bool(breakdown),
        "peers_used": used,
        "peers_missing": missing,
        "corr_current_by_peer": cur_c,
        "corr_baseline_by_peer": base_c,
    }
    return summary, values


@_tool
def recompute_vol(ticker, date, *, returns):
    """Does the vol spike survive at other window lengths, or is it a 20-day
    artifact? Annualized vol at 10, 20 and 60 days on the date, each against
    its own baseline.

    Returns vol_10d, vol_20d, vol_60d, ratio_{10,20,60}d against the baseline
    medians, and survives_all (elevated at every window).
    """
    t = _ticker(ticker)
    when = _date(date)
    r = _series(_frame(returns, "returns"), t, "return data")
    pos = _locate(r.index, when)
    values: dict[str, Any] = {"date": _iso(r.index[pos])}
    ratios = []
    for w in RECOMPUTE_WINDOWS:
        vol, base = _vol_vs_baseline(r, pos, w, t)
        if base == 0:
            raise ToolError("insufficient_data", f"{t} baseline {w}-day vol is zero")
        values[f"vol_{w}d"] = vol
        values[f"baseline_{w}d"] = base
        values[f"ratio_{w}d"] = vol / base
        ratios.append(vol / base)
    survives = all(x >= ELEVATED_RATIO for x in ratios)
    values["survives_all"] = bool(survives)

    parts = ", ".join(
        f"{w}d {_pct(values[f'vol_{w}d'])} ({values[f'ratio_{w}d']:.2f}x baseline)"
        for w in RECOMPUTE_WINDOWS
    )
    summary = (
        f"{t} vol on {values['date']}: {parts}. "
        + (
            f"Elevated (≥{ELEVATED_RATIO}x) at every window."
            if survives
            else f"Not elevated (≥{ELEVATED_RATIO}x) at every window."
        )
    )
    return summary, values


@_tool
def check_volume_profile(ticker, date, *, panel):
    """Volume confirmation, or a thin-liquidity print? Volume on the date
    against its average over the 20 sessions before.

    Returns volume, avg_20d, ratio, confirmed.
    """
    t = _ticker(ticker)
    when = _date(date)
    panel = _panel(panel)
    vol = panel.volume
    if t not in vol.columns or vol[t].dropna().empty:
        raise _unavailable(t, "volume data", panel)
    pos = _locate(vol.index, when)
    d = _iso(vol.index[pos])
    v = vol[t].iloc[pos]
    if pd.isna(v):
        raise ToolError("data_unavailable", f"no volume for {t} on {d}")
    prior = vol[t].iloc[max(0, pos - VOLUME_AVG_DAYS) : pos].dropna()
    if len(prior) < MIN_VOLUME_DAYS:
        raise ToolError(
            "insufficient_data", f"only {len(prior)} volume days before {d} (< {MIN_VOLUME_DAYS})"
        )
    avg = float(prior.mean())
    if avg <= 0:
        raise ToolError("insufficient_data", f"{t} average volume before {d} is zero")
    ratio = float(v) / avg
    confirmed = ratio >= VOLUME_CONFIRM_RATIO
    summary = (
        f"{t} volume on {d}: {float(v):,.0f} vs 20-day average {avg:,.0f} "
        f"(ratio {ratio:.2f}); "
        + ("move IS volume-confirmed." if confirmed else "NOT volume-confirmed.")
    )
    values = {
        "date": d,
        "volume": float(v),
        "avg_20d": avg,
        "ratio": ratio,
        "confirmed": bool(confirmed),
    }
    return summary, values


@_tool
def find_historical_analogs(ticker, date, window, *, returns):
    """When did this pattern occur before in this series, and what followed?
    The pattern is the `window`-day stretch ending on the date (cumulative
    return and realized vol); the 3 closest earlier episodes are matched,
    with the vol over the 20 days after each.

    Returns analog_dates, analog_distance, analog_return, analog_vol,
    subsequent_20d_vol, mean_outcome, mean_persistence (outcome vol ÷ the
    analog's own vol, averaged), pattern_return, pattern_vol.
    """
    t = _ticker(ticker)
    when = _date(date)
    w = _window(window)
    r = _series(_frame(returns, "returns"), t, "return data")
    pos = _locate(r.index, when)
    if pos + 1 < w:
        raise ToolError("insufficient_data", f"fewer than {w} returns for {t} up to the date")

    vol = _rolling_vol(r, w)
    feats = pd.DataFrame(
        {"ret": r.rolling(w).sum(), "lvol": np.log(vol.where(vol > 0))}, index=r.index
    ).iloc[: pos + 1]  # nothing after the date is read
    hist = feats.dropna()
    sd = hist.std()
    if len(hist) < 2 or not (sd > 0).all():
        raise ToolError("insufficient_data", f"not enough history for {t} to compare patterns")
    z = (feats - hist.mean()) / sd
    pattern = z.iloc[pos]
    if pattern.isna().any():
        raise ToolError("insufficient_data", f"the {w}-day pattern ending on the date is incomplete")

    last_end = pos - w - OUTCOME_DAYS  # its aftermath ends before the pattern starts
    cands = z.iloc[: last_end + 1].dropna() if last_end >= 0 else z.iloc[0:0]
    if cands.empty:
        raise ToolError(
            "insufficient_data", f"no earlier {w}-day window for {t} with a completed outcome"
        )
    dist = np.sqrt(((cands - pattern) ** 2).sum(axis=1)).sort_values(kind="stable")
    chosen: list[int] = []
    for ts in dist.index:
        e = r.index.get_loc(ts)
        if all(abs(e - c) >= w for c in chosen):
            chosen.append(e)
            if len(chosen) == N_ANALOGS:
                break

    dates, dists, a_ret, a_vol, outcome = [], [], [], [], []
    for e in chosen:
        dates.append(_iso(r.index[e]))
        dists.append(float(dist[r.index[e]]))
        a_ret.append(float(feats["ret"].iloc[e]))
        a_vol.append(float(vol.iloc[e]))
        after = r.iloc[e + 1 : e + 1 + OUTCOME_DAYS]
        outcome.append(_num(after.std() * np.sqrt(TRADING_DAYS_PER_YEAR), "analog outcome vol"))
    mean_outcome = float(np.mean(outcome))
    mean_persistence = float(np.mean([o / v for o, v in zip(outcome, a_vol)]))
    p_ret = float(feats["ret"].iloc[pos])
    p_vol = float(vol.iloc[pos])
    d = _iso(r.index[pos])

    listing = "; ".join(
        f"{ad} (return {_spct(ar)}, vol {_pct(av)} → next 20d vol {_pct(o)})"
        for ad, ar, av, o in zip(dates, a_ret, a_vol, outcome)
    )
    summary = (
        f"{t} {w}-day pattern to {d}: return {_spct(p_ret)}, vol {_pct(p_vol)}. "
        f"{len(dates)} closest earlier episode(s): {listing}. Mean next-20d vol "
        f"{_pct(mean_outcome)}, {mean_persistence:.2f}x the episodes' own vol."
        + (f" Only {len(dates)} non-overlapping analog(s) found." if len(dates) < N_ANALOGS else "")
    )
    values = {
        "date": d,
        "window": w,
        "pattern_return": p_ret,
        "pattern_vol": p_vol,
        "analog_dates": dates,
        "analog_distance": dists,
        "analog_return": a_ret,
        "analog_vol": a_vol,
        "subsequent_20d_vol": outcome,
        "mean_outcome": mean_outcome,
        "mean_persistence": mean_persistence,
    }
    return summary, values


@_tool
def decompose_drawdown(ticker, window, *, panel):
    """Single-day shock or slow grind? Finds the largest peak-to-trough
    drawdown in the last `window` days of prices and the share of it from
    the worst single day.

    Returns max_dd (positive fraction), peak_date, trough_date,
    duration_days, worst_single_day (signed simple return), worst_day_date,
    worst_day_share, shape ("shock" | "grind" | "none").
    """
    t = _ticker(ticker)
    w = _window(window)
    panel = _panel(panel)
    p = _series(panel.adj_close, t, "price data", panel)
    p = p[p > 0]
    if len(p) < w + 1:
        raise ToolError("insufficient_data", f"fewer than {w + 1} prices for {t}")
    seg = p.iloc[-(w + 1) :]
    dd = 1 - seg / seg.cummax()
    trough = int(np.argmax(dd.to_numpy()))
    max_dd = float(dd.iloc[trough])
    simple = seg.pct_change().iloc[1:]
    end = _iso(seg.index[-1])

    if max_dd <= 0:
        worst_pos = int(np.argmin(simple.to_numpy()))
        values = {
            "window": w,
            "end_date": end,
            "max_dd": 0.0,
            "peak_date": None,
            "trough_date": None,
            "duration_days": 0,
            "worst_single_day": float(simple.iloc[worst_pos]),
            "worst_day_date": _iso(simple.index[worst_pos]),
            "worst_day_share": 0.0,
            "shape": "none",
        }
        return f"{t} had no drawdown in the {w} days to {end}: every close was a new high.", values

    upto = seg.iloc[: trough + 1].to_numpy()
    peak = trough - int(np.argmax(upto[::-1] == upto.max()))  # the last high before the trough
    episode = np.log(seg.iloc[peak : trough + 1]).diff().iloc[1:]
    total = float(np.log(seg.iloc[peak] / seg.iloc[trough]))
    worst_day = episode.idxmin()
    share = float(-episode.min() / total)
    shape = "shock" if share >= SHOCK_SHARE else "grind"
    worst_simple = float(np.expm1(episode.min()))

    summary = (
        f"{t} max drawdown in the {w} days to {end}: {_pct(max_dd)}, "
        f"{_iso(seg.index[peak])} to {_iso(seg.index[trough])} ({trough - peak} sessions). "
        f"Worst day {_iso(worst_day)} at {_spct(worst_simple)} is {share:.0%} of the decline: "
        f"a {shape.upper()}."
    )
    values = {
        "window": w,
        "end_date": end,
        "max_dd": max_dd,
        "peak_date": _iso(seg.index[peak]),
        "trough_date": _iso(seg.index[trough]),
        "duration_days": trough - peak,
        "worst_single_day": worst_simple,
        "worst_day_date": _iso(worst_day),
        "worst_day_share": share,
        "shape": shape,
    }
    return summary, values


@_tool
def check_breach_clustering(ticker, *, backtest, returns):
    """Isolated VaR breach or part of a cluster? Lists the 95% VaR backtest's
    breach dates, the longest run of consecutive breached sessions, recent
    breaches, and the Christoffersen independence verdict.

    Returns breach_dates, n_breaches, expected_breaches, max_consecutive,
    breaches_last_20d, p_value_ind, clustered (Christoffersen rejects
    independence).
    """
    t = _ticker(ticker)
    if not isinstance(backtest, Mapping):
        raise ToolError("context_unavailable", "backtest results are not available")
    bt = backtest.get(t)
    if bt is None:
        raise ToolError(
            "data_unavailable", f"no backtest for {t}; only portfolio holdings are backtested"
        )
    if len(bt.breach_dates) != bt.n_breaches:
        raise ToolError(
            "data_unavailable",
            f"the backtest for {t} records {len(bt.breach_dates)} breach dates "
            f"for {bt.n_breaches} breaches",
        )
    # The ticker's valid-return days are the backtest's test-day calendar.
    calendar = _series(_frame(returns, "returns"), t, "return data").index
    pos = calendar.get_indexer(pd.DatetimeIndex(bt.breach_dates))
    if (pos < 0).any():
        raise ToolError("data_unavailable", f"{t} breach dates are not in its return series")
    pos = np.sort(pos)

    max_run = run = 0
    for i, p in enumerate(pos):
        run = run + 1 if i and p == pos[i - 1] + 1 else 1
        max_run = max(max_run, run)
    recent = int((pos >= len(calendar) - RECENT_BREACH_DAYS).sum())
    clustered = not bt.independent
    dates = [d.isoformat() for d in bt.breach_dates]

    summary = (
        f"{t}: {bt.n_breaches} breaches of 95% VaR vs {bt.expected_breaches:.1f} expected "
        f"over {bt.n_days} test days; longest run {max_run} consecutive session(s); "
        f"{recent} in the last {RECENT_BREACH_DAYS} sessions. Christoffersen p={bt.p_value_ind:.3f}: "
        + ("breaches ARE clustered." if clustered else "no significant clustering.")
        + (f" Most recent: {', '.join(dates[-3:])}." if dates else "")
    )
    values = {
        "n_breaches": bt.n_breaches,
        "expected_breaches": float(bt.expected_breaches),
        "n_days": bt.n_days,
        "breach_dates": dates,
        "max_consecutive": int(max_run),
        "breaches_last_20d": recent,
        "p_value_ind": float(bt.p_value_ind),
        "clustered": bool(clustered),
    }
    return summary, values


@_tool
def check_data_integrity(ticker, date, *, panel):
    """Gaps, zero-volume days, or repeated prices around the flagged date?
    Scans the 10 sessions either side of the date in the price and volume
    data.

    Returns gaps (sessions with no price or volume), zero_volume_days,
    repeated_prices (closes equal to the previous close), the dates of each,
    and suspect.
    """
    t = _ticker(ticker)
    when = _date(date)
    panel = _panel(panel)
    px_all, vol_all = panel.adj_close, panel.volume
    if t not in px_all.columns or px_all[t].dropna().empty:
        raise _unavailable(t, "price data", panel)
    idx = px_all.index
    pos = _locate(idx, when)
    span = idx[max(0, pos - INTEGRITY_HALF_WIDTH) : pos + INTEGRITY_HALF_WIDTH + 1]
    px = px_all[t].reindex(span)
    vv = vol_all[t].reindex(span) if t in vol_all.columns else pd.Series(np.nan, index=span)

    gap_mask = px.isna() | vv.isna()
    zero_mask = vv == 0
    valid = px.dropna()
    repeated = valid.index[1:][valid.to_numpy()[1:] == valid.to_numpy()[:-1]]
    gaps, zeros, reps = int(gap_mask.sum()), int(zero_mask.sum()), len(repeated)
    suspect = gaps > 0 or zeros > 0 or reps >= REPEATED_PRICE_SUSPECT
    d = _iso(idx[pos])

    summary = (
        f"{t} data {_iso(span[0])} to {_iso(span[-1])} ({len(span)} sessions around {d}): "
        f"{gaps} gap(s), {zeros} zero-volume day(s), {reps} repeated close(s); "
        + ("data looks SUSPECT." if suspect else "no integrity problems found.")
    )
    values = {
        "date": d,
        "span_start": _iso(span[0]),
        "span_end": _iso(span[-1]),
        "n_sessions": len(span),
        "gaps": gaps,
        "zero_volume_days": zeros,
        "repeated_prices": reps,
        "gap_dates": [_iso(x) for x in span[gap_mask.to_numpy()]],
        "zero_volume_dates": [_iso(x) for x in span[zero_mask.to_numpy()]],
        "repeated_price_dates": [_iso(x) for x in repeated],
        "suspect": bool(suspect),
    }
    return summary, values
