"""T2.5: anomaly detection (Design §10.4)."""

from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from riskpilot.core.anomaly import (
    anomaly_features,
    detect_iforest,
    detect_zscore,
    merge_anomalies,
    rank_anomalies,
    top_anomalies,
    trailing_zscore,
)
from riskpilot.models import AnomalyRecord

WARMUP = 250
LOOKBACK = 504
N = WARMUP + LOOKBACK
W = 60
IDX = pd.bdate_range("2021-01-01", periods=N, name="date")
ZS = dict(lookback_days=LOOKBACK, zscore_window=W, threshold=3.0)
IF = dict(lookback_days=LOOKBACK, zscore_window=W, contamination=0.02, random_state=42)


def returns_frame(seed: int, tickers=("AAPL", "MSFT")) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({t: rng.normal(0, 0.01, N) for t in tickers}, index=IDX)


def volume_frame(seed: int, tickers=("AAPL", "MSFT")) -> pd.DataFrame:
    # Price-row index: one row before the first return, as in MarketPanel.
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(IDX[0] - pd.offsets.BDay(1), periods=N + 1, name="date")
    return pd.DataFrame({t: np.exp(rng.normal(14, 0.2, N + 1)) for t in tickers}, index=idx)


def record(day: int, *, method: str, severity: str = "low", score: float = 3.2,
           ticker: str = "AAPL", metric: str | None = None) -> AnomalyRecord:  # fmt: skip
    return AnomalyRecord(
        ticker=ticker,
        observed_on=dt.date(2023, 1, 2) + dt.timedelta(days=day),
        method=method,
        metric=metric or ("return" if method == "zscore" else "multivariate"),
        value=-0.05,
        score=score,
        severity=severity,
        agreement="zscore_only" if method == "zscore" else "iforest_only",
    )


# --------------------------------------------------------------------------
# Named tests (tasks.md T2.5, design §15)
# --------------------------------------------------------------------------


def test_zscore_flags_spike():
    returns = returns_frame(0)
    day = N - 100
    base = returns["AAPL"].iloc[day - W : day]
    returns.iloc[day, 0] = base.mean() - 5 * base.std()  # exactly 5σ below its baseline

    flags = detect_zscore(returns, ["AAPL"], **ZS)
    spike = [r for r in flags if r.metric == "return" and r.observed_on == IDX[day].date()]

    assert len(spike) == 1
    assert spike[0].score == pytest.approx(-5.0)  # baseline excludes the spike itself
    assert spike[0].severity == "high"
    assert spike[0].value == returns.iloc[day, 0]


def test_iforest_deterministic():
    returns, volume = returns_frame(1), volume_frame(2)
    first = detect_iforest(returns, volume, ["AAPL", "MSFT"], **IF)
    second = detect_iforest(returns, volume, ["AAPL", "MSFT"], **IF)

    assert first.records == second.records
    assert first.records  # it does flag something
    for t in ("AAPL", "MSFT"):
        pd.testing.assert_series_equal(first.scores[t], second.scores[t])


def test_agreement_promotes_severity():
    z_low = record(0, method="zscore", severity="low")
    z_vol = record(0, method="zscore", severity="medium", metric="vol_20d")
    z_high = record(1, method="zscore", severity="high", score=4.5)
    forest = [record(0, method="iforest", score=-0.7), record(1, method="iforest", score=-0.7)]

    merged = merge_anomalies([z_low, z_vol, z_high, *forest])

    assert all(r.agreement == "both" for r in merged)
    assert all(r.method == "zscore" for r in merged)  # forest records absorbed
    by = {(r.observed_on, r.metric): r.severity for r in merged}
    assert by[(z_low.observed_on, "return")] == "medium"  # low → medium
    assert by[(z_vol.observed_on, "vol_20d")] == "high"  # medium → high
    assert by[(z_high.observed_on, "return")] == "high"  # high stays high


def test_agreement_clamps_iforest_only():
    forest = dataclasses.replace(record(5, method="iforest", score=-0.8), severity="medium")
    z = record(9, method="zscore", severity="medium")

    merged = merge_anomalies([forest, z])
    f = next(r for r in merged if r.method == "iforest")
    assert f.agreement == "iforest_only"
    assert f.severity == "low"
    assert f.score == -0.8  # the raw score survives the clamp
    assert next(r for r in merged if r.method == "zscore").agreement == "zscore_only"


# --------------------------------------------------------------------------
# Supporting tests
# --------------------------------------------------------------------------


def test_zscore_baseline_excludes_day_t():
    s = pd.Series(np.r_[np.tile([0.01, -0.01], 30), 1.0])
    z = trailing_zscore(s, W)
    # Baseline: 60 alternating ±1% → mean 0, sample std 0.01·sqrt(60/59).
    assert z.iloc[-1] == pytest.approx(1.0 / (0.01 * np.sqrt(60 / 59)))
    assert z.iloc[-1] > 7.6  # impossible if day t were in its own baseline
    assert z.iloc[:W].isna().all()


def test_zscore_scans_lookback_window_only():
    returns = returns_frame(3)
    returns.iloc[100, 0] = -0.2  # in the warm-up rows
    flags = detect_zscore(returns, ["AAPL"], **ZS)
    assert all(r.observed_on >= IDX[WARMUP].date() for r in flags)


def test_zscore_flags_volatility_jump():
    returns = returns_frame(4)
    returns.iloc[-30:, 0] *= 6  # volatility regime change
    flags = detect_zscore(returns, ["AAPL"], **ZS)
    assert any(r.metric == "vol_20d" and r.score > 3 for r in flags)


def test_iforest_keeps_raw_score_for_every_window_day():
    returns, volume = returns_frame(5), volume_frame(6)
    scan = detect_iforest(returns, volume, ["AAPL", "MSFT"], **IF)

    for t in ("AAPL", "MSFT"):
        assert len(scan.scores[t]) == LOOKBACK  # every day, not just flagged ones
        assert scan.scores[t].index[0] == IDX[WARMUP]
    # Flags are the lowest scores; contamination sets how many.
    flagged = [r for r in scan.records if r.ticker == "AAPL"]
    assert len(flagged) == pytest.approx(0.02 * LOOKBACK, abs=1)
    assert max(r.score for r in flagged) <= scan.scores["AAPL"].sort_values().iloc[len(flagged)]
    assert {r.score for r in flagged} == {scan.scores["AAPL"][pd.Timestamp(r.observed_on)]
                                          for r in flagged}  # fmt: skip


def test_iforest_finds_multivariate_outlier():
    # A day with a large drop on 8× normal volume, right after a calm stretch.
    returns, volume = returns_frame(7), volume_frame(8)
    day = N - 50
    returns.iloc[day, 0] = -0.06
    volume.iloc[day + 1, 0] *= 8  # volume index is one row ahead of returns
    scan = detect_iforest(returns, volume, ["AAPL"], **IF)

    assert IDX[day].date() in {r.observed_on for r in scan.records}
    assert scan.scores["AAPL"].idxmin() == IDX[day]


def test_volume_z_uses_log_volume_and_trailing_baseline():
    returns, volume = returns_frame(9), volume_frame(10)
    feats = anomaly_features(returns["AAPL"], volume["AAPL"], zscore_window=W)
    assert list(feats.columns) == ["ret", "vol_20d", "vol_chg", "volume_z"]
    log_v = np.log(volume["AAPL"].reindex(returns.index))
    pd.testing.assert_series_equal(
        feats["volume_z"], trailing_zscore(log_v, W), check_names=False
    )
    assert feats.iloc[-LOOKBACK:].notna().all().all()  # warm-up fills every baseline


def test_detectors_skip_context_tickers():
    returns = returns_frame(11, ("AAPL", "SPY"))
    returns.iloc[-10, 1] = -0.3  # a crash in the context ticker
    volume = volume_frame(12, ("AAPL", "SPY"))
    assert all(r.ticker == "AAPL" for r in detect_zscore(returns, ["AAPL"], **ZS))
    scan = detect_iforest(returns, volume, ["AAPL"], **IF)
    assert set(scan.scores) == {"AAPL"}
    with pytest.raises(KeyError, match="NVDA"):
        detect_zscore(returns, ["NVDA"], **ZS)


def test_ranking_and_cap():
    both = merge_anomalies([record(0, method="zscore"), record(0, method="iforest")])[0]
    z_high = record(1, method="zscore", severity="high", score=5.0)
    z_low = record(2, method="zscore", severity="low", score=3.1)
    f_strong = record(3, method="iforest", score=-0.8)
    f_weak = record(4, method="iforest", score=-0.6)

    merged = merge_anomalies([f_weak, z_low, f_strong, z_high,
                              record(0, method="zscore"), record(0, method="iforest")])  # fmt: skip
    assert merged[0] == both  # both → zscore_only → iforest_only
    assert [r.observed_on for r in merged[1:]] == [
        z_high.observed_on, z_low.observed_on, f_strong.observed_on, f_weak.observed_on,
    ]  # fmt: skip
    assert len(merged) == 5  # merge keeps everything; the cap is separate

    capped = top_anomalies(merged + [record(0, method="zscore", ticker="MSFT")], 3)
    assert [r.ticker for r in capped].count("AAPL") == 3
    assert [r.ticker for r in capped].count("MSFT") == 1
    assert [r for r in capped if r.ticker == "AAPL"] == merged[:3]  # top 3 by rank
    assert rank_anomalies(reversed(merged)) == merged
