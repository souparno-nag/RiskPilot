"""VaR backtest: rolling out-of-sample VaR, Kupiec and Christoffersen (Design §10.3).

Pure: no I/O.

**Out of sample.** The VaR for test day ``t`` is the historical VaR of the
``window`` returns strictly *before* ``t``. Day ``t`` itself and everything
after it are never read, so altering them can't move the estimate
(`test_backtest_no_lookahead`).

**Test period = the lookback window.** ``returns`` holds the
``backtest_window`` warm-up rows before the ``lookback_days`` rows, so the
test days are the last ``lookback_days`` rows and the first test day's
estimation window is exactly the warm-up. With 250 + 504 rows that gives 504
test days and ~25 expected breaches at 95%.

**Gaps.** A test day with no return is skipped (not counted). An estimation
window uses its valid returns and needs at least half of ``window`` of them;
otherwise that day is skipped too.

**Kupiec** (unconditional coverage) and **Christoffersen** (independence)
are likelihood-ratio tests with one degree of freedom. Log-likelihoods use
``xlogy`` (``0·ln 0 = 0``), so zero or all breaches give a finite LR rather
than a ``log(0)`` crash. Christoffersen with no transitions to test returns
``LR_ind = 0``, ``independent=True`` and a note.

**Three-state status**, never a bare boolean (§10.3):
``inconclusive`` if fewer than ``min_test_days`` test days or fewer than
``min_breaches_for_conclusive`` breaches; else ``calibrated`` if Kupiec's
p-value exceeds ``kupiec_alpha`` and breaches are independent; else
``miscalibrated``. ``low_power_warning`` is set below
``low_power_breach_threshold`` breaches (~25 expected at n≈500 is weak power).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

from riskpilot.models import BacktestResult

MIN_TEST_DAYS = 250  # §10.3's three-state rule


# --------------------------------------------------------------------------
# Rolling out-of-sample VaR
# --------------------------------------------------------------------------


def rolling_var(
    returns: pd.Series, *, window: int, confidence: float, lookback_days: int | None = None
) -> pd.Series:
    """Out-of-sample VaR for each test day, as a positive loss fraction.

    ``var[t] = -percentile(returns[t-window : t], 100·(1-confidence))``,
    strictly past data. Test days are the rows from ``window`` on, limited to
    the last ``lookback_days`` rows when given. Indexed by those test days;
    NaN where the estimation window has too few valid returns.
    """
    r = returns.to_numpy(dtype="float64")
    first = window if lookback_days is None else max(window, len(r) - lookback_days)
    q = 100 * (1 - confidence)
    min_valid = max(1, window // 2)
    out = np.full(max(len(r) - first, 0), np.nan)
    for i, t in enumerate(range(first, len(r))):
        past = r[t - window : t]  # rows before t only; t is never read
        past = past[~np.isnan(past)]
        if len(past) >= min_valid:
            out[i] = -np.percentile(past, q)
    return pd.Series(out, index=returns.index[first:], name="var")


def breaches(returns: pd.Series, var: pd.Series) -> pd.Series:
    """Boolean breach series over the test days where both values exist.

    A breach is a loss beyond the VaR: ``return < -var``.
    """
    r = returns.reindex(var.index)
    ok = r.notna() & var.notna()
    return (r[ok] < -var[ok]).rename("breach")


# --------------------------------------------------------------------------
# Likelihood-ratio tests
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class KupiecResult:
    lr_uc: float
    p_value: float


@dataclass(frozen=True)
class ChristoffersenResult:
    lr_ind: float
    p_value: float
    independent: bool
    note: str | None
    n_00: int
    n_01: int
    n_10: int
    n_11: int


def kupiec(n: int, x: int, p: float) -> KupiecResult:
    """Kupiec proportion-of-failures LR (df=1) for ``x`` breaches in ``n`` days.

    ``p`` is the expected breach probability (``1 - confidence``).
    """
    if n == 0:
        return KupiecResult(lr_uc=0.0, p_value=1.0)
    pi = x / n
    ll_null = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll_alt = xlogy(n - x, 1 - pi) + xlogy(x, pi)
    lr = max(float(-2 * (ll_null - ll_alt)), 0.0)  # clip -0.0 / rounding noise
    return KupiecResult(lr_uc=lr, p_value=float(chi2.sf(lr, df=1)))


def christoffersen(breach: Sequence[bool] | np.ndarray, alpha: float) -> ChristoffersenResult:
    """Christoffersen independence LR (df=1) on a breach sequence in day order."""
    b = np.asarray(breach, dtype=bool)
    prev, curr = b[:-1], b[1:]
    n_00 = int(np.sum(~prev & ~curr))
    n_01 = int(np.sum(~prev & curr))
    n_10 = int(np.sum(prev & ~curr))
    n_11 = int(np.sum(prev & curr))
    counts = dict(n_00=n_00, n_01=n_01, n_10=n_10, n_11=n_11)

    if n_00 + n_01 == 0 or n_10 + n_11 == 0:
        which = "no day without a breach" if n_00 + n_01 == 0 else "no breach day"
        return ChristoffersenResult(
            lr_ind=0.0,
            p_value=1.0,
            independent=True,
            note=f"Christoffersen: {which} is followed by another test day, so there "
            "are no transitions to test; independence assumed",
            **counts,
        )

    pi_0 = n_01 / (n_00 + n_01)
    pi_1 = n_11 / (n_10 + n_11)
    pi = (n_01 + n_11) / (n_00 + n_01 + n_10 + n_11)
    ll_null = xlogy(n_00 + n_10, 1 - pi) + xlogy(n_01 + n_11, pi)
    ll_alt = (
        xlogy(n_00, 1 - pi_0) + xlogy(n_01, pi_0) + xlogy(n_10, 1 - pi_1) + xlogy(n_11, pi_1)
    )
    lr = max(float(-2 * (ll_null - ll_alt)), 0.0)
    p_value = float(chi2.sf(lr, df=1))
    return ChristoffersenResult(
        lr_ind=lr, p_value=p_value, independent=p_value > alpha, note=None, **counts
    )


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def evaluate_breaches(
    ticker: str,
    breach: Sequence[bool] | np.ndarray | pd.Series,
    *,
    confidence: float,
    kupiec_alpha: float,
    christoffersen_alpha: float,
    min_breaches_for_conclusive: int,
    low_power_breach_threshold: int,
    min_test_days: int = MIN_TEST_DAYS,
) -> BacktestResult:
    """`BacktestResult` for a breach sequence (one entry per test day, in order).

    A `pd.Series` indexed by test day (what `breaches` returns) also fills
    ``breach_dates``; a bare array has no dates, so they stay empty.
    """
    b = np.asarray(breach, dtype=bool)
    breach_dates = (
        [pd.Timestamp(d).date() for d in breach.index[b]] if isinstance(breach, pd.Series) else []
    )
    n, x = int(b.size), int(b.sum())
    p = 1 - confidence
    uc = kupiec(n, x, p)
    ind = christoffersen(b, christoffersen_alpha)

    notes = []
    if x == 0:
        notes.append(
            "zero breaches: the model may be too conservative, but at this sample "
            "size that can't be told apart from luck"
        )
    elif x == n:
        notes.append("every test day breached: the VaR model has failed outright")
    if n < min_test_days:
        notes.append(f"only {n} test days (< {min_test_days})")
    if ind.note:
        notes.append(ind.note)

    if n < min_test_days or x < min_breaches_for_conclusive:
        status = "inconclusive"
    elif uc.p_value > kupiec_alpha and ind.independent:
        status = "calibrated"
    else:
        status = "miscalibrated"

    return BacktestResult(
        ticker=ticker,
        confidence=confidence,
        n_days=n,
        n_breaches=x,
        expected_breaches=n * p,
        breach_rate=x / n if n else float("nan"),
        lr_uc=uc.lr_uc,
        p_value_uc=uc.p_value,
        lr_ind=ind.lr_ind,
        p_value_ind=ind.p_value,
        independent=ind.independent,
        status=status,
        low_power_warning=x < low_power_breach_threshold,
        note="; ".join(notes) or None,
        breach_dates=breach_dates,
    )


def backtest(
    ticker: str,
    returns: pd.Series,
    *,
    window: int,
    lookback_days: int,
    confidence: float,
    kupiec_alpha: float,
    christoffersen_alpha: float,
    min_breaches_for_conclusive: int,
    low_power_breach_threshold: int,
    min_test_days: int = MIN_TEST_DAYS,
) -> BacktestResult:
    """Backtest one ticker's out-of-sample historical VaR over the lookback window."""
    var = rolling_var(returns, window=window, confidence=confidence, lookback_days=lookback_days)
    return evaluate_breaches(
        ticker,
        breaches(returns, var),
        confidence=confidence,
        kupiec_alpha=kupiec_alpha,
        christoffersen_alpha=christoffersen_alpha,
        min_breaches_for_conclusive=min_breaches_for_conclusive,
        low_power_breach_threshold=low_power_breach_threshold,
        min_test_days=min_test_days,
    )


def run_backtests(
    returns: pd.DataFrame,
    portfolio_tickers: Sequence[str],
    **params,
) -> dict[str, BacktestResult]:
    """`backtest` for every holding (context tickers are skipped), in portfolio order.

    ``params`` are `backtest`'s keyword arguments.
    """
    missing = [t for t in portfolio_tickers if t not in returns.columns]
    if missing:
        raise KeyError(f"holdings missing from returns: {missing}")
    return {t: backtest(t, returns[t], **params) for t in portfolio_tickers}
