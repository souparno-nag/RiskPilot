"""Isolation-forest contamination sensitivity check (Design §10.4, tasks T2.5).

Runs both detectors on the configured holdings for a turbulent and a calm
window and prints a markdown table for README.md. Real data: fetch_panel
goes through yfinance and the parquet cache.

    .venv/bin/python eval/contamination_sensitivity.py

Per window and contamination C, across the holdings:

- *forest flags*: days the forest flags. C is the flag rate, so this is
  ~C × lookback days per ticker whatever the market did.
- *also z-score*: forest flags on a day the z-score detector also flagged
  (they'd merge as ``both``), and that share of the forest's flags.
- *in last 20d*: forest flags in the window's last 20 trading days. For the
  March-2020 window that is the crash; a uniform spread would put
  20 / lookback ≈ 4% there.
- *in C=0.01 set*: how many of the C=0.01 flags are also flagged at this C.
  With a fixed random_state the trees don't depend on C (only the threshold
  does), so the sets should nest.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskpilot.adapters.config_loader import load_config  # noqa: E402
from riskpilot.adapters.market_data import fetch_panel  # noqa: E402
from riskpilot.core.anomaly import detect_iforest, detect_zscore  # noqa: E402
from riskpilot.core.returns import compute_returns  # noqa: E402

WINDOWS = {"March 2020 (turbulent)": dt.date(2020, 3, 20), "mid-2017 (calm)": dt.date(2017, 6, 30)}
CONTAMINATIONS = (0.01, 0.02, 0.05)
RECENT_DAYS = 20


def scan(cfg, as_of: dt.date, contaminations) -> tuple[list[dict], dict]:
    th = cfg.thresholds
    lookback = cfg.portfolio.lookback_days
    panel = fetch_panel(cfg, as_of=as_of)
    result = compute_returns(panel, th.min_observations)
    returns, tickers = result.returns, list(cfg.portfolio_tickers)

    z = detect_zscore(returns, tickers, lookback_days=lookback,
                      zscore_window=th.zscore_window, threshold=th.zscore_threshold)  # fmt: skip
    z_days = {(r.ticker, r.observed_on) for r in z}
    window = returns.index[-lookback:]
    recent = {d.date() for d in window[-RECENT_DAYS:]}

    sets = {}
    for c in contaminations:
        found = detect_iforest(returns, result.panel.volume, tickers, lookback_days=lookback,
                               zscore_window=th.zscore_window, contamination=c,
                               random_state=th.iforest_random_state)  # fmt: skip
        sets[c] = {(r.ticker, r.observed_on) for r in found.records}

    base = sets[min(contaminations)]
    rows = []
    for c in contaminations:
        flags = sets[c]
        both = flags & z_days
        rows.append(
            {
                "C": c,
                "flags": len(flags),
                "per_ticker": len(flags) / len(tickers),
                "both": len(both),
                "both_pct": len(both) / len(flags) if flags else 0.0,
                "recent": sum(d in recent for _, d in flags),
                "nested": len(base & flags),
                "base": len(base),
            }
        )
    info = {
        "window": f"{window[0].date()} → {window[-1].date()}",
        "z_flags": len(z),
        "z_days": len(z_days),
        "z_recent": sum(d in recent for _, d in z_days),
        "recent_from": min(recent),
        "last_data": panel.last_data_date,
    }
    return rows, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--contamination", type=float, nargs="+", default=list(CONTAMINATIONS))
    args = ap.parse_args()

    cfg = load_config()
    n = len(cfg.portfolio_tickers)
    print(f"Holdings: {', '.join(cfg.portfolio_tickers)}; lookback {cfg.portfolio.lookback_days} "
          f"days; random_state {cfg.thresholds.iforest_random_state}; z threshold "
          f"{cfg.thresholds.zscore_threshold}\n")  # fmt: skip
    print("| Window (as_of) | C | Forest flags (per ticker) | Also z-score | "
          f"In last {RECENT_DAYS}d | C={min(args.contamination)} flags kept |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    notes = []
    for label, as_of in WINDOWS.items():
        rows, info = scan(cfg, as_of, sorted(args.contamination))
        for r in rows:
            print(
                f"| {label} ({as_of}) | {r['C']:.2f} | {r['flags']} ({r['per_ticker']:.1f}) | "
                f"{r['both']} ({r['both_pct']:.0%}) | {r['recent']} ({r['recent'] / r['flags']:.0%}) | "
                f"{r['nested']}/{r['base']} |"
            )
        notes.append(
            f"- {label}: window {info['window']} (last data {info['last_data']}); "
            f"z-score flagged {info['z_flags']} records on {info['z_days']} ticker-days, "
            f"{info['z_recent']} of them in the last {RECENT_DAYS}d (from {info['recent_from']}). "
            f"{n} holdings."
        )
    print()
    print("\n".join(notes))


if __name__ == "__main__":
    main()
