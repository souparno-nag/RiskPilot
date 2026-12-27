"""The writer's recent context (Design §12.2). Offline, synthetic returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from riskpilot.core import context

DAYS = pd.bdate_range("2023-01-02", periods=300)


def series(scale_last: float = 1.0) -> pd.Series:
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, len(DAYS)), index=DAYS)
    r.iloc[-20:] *= scale_last
    return r


def test_volatility_level_ranks_against_own_history():
    assert context.volatility_level(series(0.1), 252) == "very low"
    assert context.volatility_level(series(5.0), 252) == "very high"


def test_large_fall_needs_a_loss_beyond_var():
    r = series()
    r.iloc[-2] = -0.08
    assert context.large_fall(r, 0.02, 5) == (DAYS[-2].date().isoformat(), -0.08)
    assert context.large_fall(r, 0.10, 5) is None  # within VaR: not reported
    assert context.large_fall(r.iloc[:-5], 0.02, 5) != (DAYS[-2].date().isoformat(), -0.08)


def test_direction_words():
    up = pd.Series(0.01, index=DAYS)
    assert context.direction(up, 5) == "rising"
    assert context.direction(-up, 5) == "falling"
    assert context.direction(up * 0.1, 5) == "roughly flat"
