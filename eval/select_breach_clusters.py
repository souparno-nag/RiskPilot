"""Choose the eval's breach-cluster cases by rule (eval/README.md, design §14.1).

For each holding of the house portfolio: the out-of-sample 95% historical VaR
over the whole cached history (`core.backtest.rolling_var`, window
``backtest_window``) and its breach series (`core.backtest.breaches`). A
business day's score is the most breaches any one holding had in the last 20
trading days. Candidates near a hand-picked case (``high_vol`` / ``calm`` in
eval/cases.yaml, or the dates given with ``--exclude``) are dropped; then the
top scores are picked greedily, each at least ``--spacing`` business days from
the others.

Deterministic, no LLM, cached prices only (data/cache, no network):

    .venv/bin/python eval/select_breach_clusters.py
    .venv/bin/python eval/select_breach_clusters.py --top 15   # show more candidates
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskpilot.adapters.config_loader import load_config  # noqa: E402
from riskpilot.adapters.market_data import DEFAULT_CACHE_DIR, read_cache  # noqa: E402
from riskpilot.core.backtest import breaches, rolling_var  # noqa: E402

CASES = ROOT / "eval" / "cases.yaml"
HAND_PICKED = ("high_vol", "calm")
CLUSTER_DAYS = 20  # check_breach_clustering's breaches_last_20d
END = dt.date(2026, 11, 30)
# The cached history when the cases were chosen (eval/README.md). Pinned: an
# eval run for an older case extends the cache backwards, and the rule must
# give the same picks afterwards.
DATA_START = dt.date(2014, 5, 27)


def hand_picked_dates(path: Path = CASES) -> list[dt.date]:
    if not path.exists():
        return []
    cases = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return [c["as_of"] for c in cases if c.get("stratum") in HAND_PICKED]


def cluster_scores(tickers, window: int, confidence: float = 0.95) -> pd.DataFrame:
    """Per holding, breaches in the last 20 trading days, for every scored day."""
    counts = {}
    for t in tickers:
        entry = read_cache(DEFAULT_CACHE_DIR, t)
        if entry is None:
            raise SystemExit(f"no cached prices for {t} in {DEFAULT_CACHE_DIR}")
        prices = entry.data["adj_close"].astype("float64")
        prices = prices[prices.index >= pd.Timestamp(DATA_START)]
        returns = np.log(prices).diff().dropna()
        var = rolling_var(returns, window=window, confidence=confidence)
        hit = breaches(returns, var).astype(int)
        counts[t] = hit.rolling(CLUSTER_DAYS).sum()
    return pd.DataFrame(counts).dropna()


def bdays_apart(a: dt.date, b: dt.date) -> int:
    lo, hi = sorted((a, b))
    return len(pd.bdate_range(lo, hi)) - 1


def select(scores: pd.DataFrame, exclude: list[dt.date], n: int, spacing: int) -> list[tuple[dt.date, int, str]]:
    best = scores.max(axis=1)
    who = scores.idxmax(axis=1)
    ranked = sorted(
        ((d.date(), int(best[d]), who[d]) for d in scores.index if d.date() <= END),
        key=lambda x: (-x[1], x[0]),
    )
    picks: list[tuple[dt.date, int, str]] = []
    for day, score, ticker in ranked:
        if any(bdays_apart(day, e) < spacing for e in exclude):
            continue
        if any(bdays_apart(day, p[0]) < spacing for p in picks):
            continue
        picks.append((day, score, ticker))
        if len(picks) == n:
            break
    return picks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--spacing", type=int, default=126, help="business days between picks and exclusions")
    parser.add_argument("--exclude", type=dt.date.fromisoformat, action="append", default=[])
    parser.add_argument("--top", type=int, default=0, help="also print the N best candidates before exclusion")
    args = parser.parse_args(argv)

    cfg = load_config(benchmark_probe=lambda t: True)
    exclude = hand_picked_dates() + args.exclude
    scores = cluster_scores(cfg.portfolio_tickers, cfg.thresholds.backtest_window)
    print(f"scored {len(scores)} days, {scores.index[0].date()} to {scores.index[-1].date()}; "
          f"excluding within {args.spacing} business days of: {', '.join(map(str, sorted(exclude))) or 'none'}")  # fmt: skip
    if args.top:
        best = scores.max(axis=1).sort_values(ascending=False, kind="stable").head(args.top)
        for d, s in best.items():
            print(f"  candidate {d.date()}  {int(s)} breaches in {CLUSTER_DAYS} days ({scores.loc[d].idxmax()})")
    picks = select(scores, exclude, args.n, args.spacing)
    print("picks:")
    for day, score, ticker in picks:
        print(f"  {day}  {score} breaches in the last {CLUSTER_DAYS} days ({ticker})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
