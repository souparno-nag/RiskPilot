"""RiskPilot dashboard (Design §13). Renders results; computes no risk numbers.

So far: a sidebar, a Run button, portfolio metric cards, the per-asset
table and the correlation matrix, all read from the `RiskSnapshot`. Until
the LangGraph pipeline exists (T3.3), Run calls the stages directly:
``fetch_panel`` → ``compute_returns`` → ``compute_snapshot``.
Every figure comes from ``riskpilot.core``; this file only arranges and
formats them.

Rules from §13:

- ``@st.cache_data(ttl=3600)`` sits on the price fetch and nothing else.
- Streamlit reruns this script top to bottom on every widget change, so the
  pipeline runs only when Run is clicked, never on load. The last result is
  kept in ``st.session_state`` and redrawn on later reruns.

Run with ``streamlit run app/dashboard.py`` from the repo root.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import sys
from pathlib import Path

# `streamlit run app/dashboard.py` puts app/ on sys.path, not the repo root,
# and riskpilot isn't pip-installed (pytest.ini sets pythonpath instead).
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from riskpilot.adapters import config_loader, market_data  # noqa: E402
from riskpilot.core import returns as core_returns  # noqa: E402
from riskpilot.core import risk  # noqa: E402
from riskpilot.models import AssetRisk, MarketPanel, PortfolioRisk  # noqa: E402

RESULT_KEY = "riskpilot_result"


# --------------------------------------------------------------------------
# Data: the only cached call
# --------------------------------------------------------------------------


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_panel_cached(
    _cfg: config_loader.RiskPilotConfig, cache_key: tuple, as_of: dt.date | None
) -> MarketPanel:
    """``fetch_panel`` behind Streamlit's cache.

    ``_cfg`` isn't hashed (leading underscore); ``cache_key`` stands in for
    it. The key includes the last completed US session, so a panel cached
    before the close isn't served after it (§10.0).
    """
    return market_data.fetch_panel(_cfg, as_of=as_of)


def _cache_key(cfg: config_loader.RiskPilotConfig, as_of: dt.date | None) -> tuple:
    return (
        tuple(cfg.universe),
        cfg.portfolio.lookback_days,
        cfg.thresholds.backtest_window,
        as_of,
        market_data.last_complete_session(dt.datetime.now().astimezone()),
    )


# --------------------------------------------------------------------------
# Pipeline (stand-in for the graph until T3.3)
# --------------------------------------------------------------------------


def run_pipeline(cfg: config_loader.RiskPilotConfig, as_of: dt.date | None) -> dict:
    """Fetch → returns → `RiskSnapshot`. Returns a state-shaped dict (§9).

    A holding without enough history ends the run with its message in
    ``errors``, as the graph's data stage will (§10.1, §17).
    """
    risk.check_metric_config(cfg.thresholds.var_confidence, cfg.thresholds.vol_windows)
    panel = fetch_panel_cached(cfg, _cache_key(cfg, as_of), as_of)
    state: dict = {"panel": panel, "lookback_days": cfg.portfolio.lookback_days, "errors": []}
    try:
        result = core_returns.compute_returns(panel, cfg.thresholds.min_observations)
    except core_returns.InsufficientHistoryError as e:
        state["errors"].append(str(e))
        return state
    state.update(
        panel=result.panel,
        returns=result.returns,
        dropped=result.dropped,
        snapshot=risk.compute_snapshot(
            result.returns,
            {t: cfg.portfolio.weights[t] for t in cfg.portfolio_tickers},
            as_of=result.panel.as_of,
            lookback_days=cfg.portfolio.lookback_days,
            direction_lag_days=cfg.thresholds.direction_lag_days,
        ),
    )
    return state


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

_VAR_LABEL = {name: f"VaR {round(c * 100)}%" for name, c in risk.VAR_LEVELS.items()}


def asset_table(
    per_asset: dict[str, AssetRisk], weights: dict[str, float], var_fields: list[str]
) -> pd.DataFrame:
    """Lay the `AssetRisk` values out as rows. No arithmetic: values pass through."""
    rows = []
    for ticker, a in per_asset.items():
        row = {"Ticker": ticker, "Weight": weights[ticker]}
        for f in var_fields:
            row[_VAR_LABEL[f]] = getattr(a, f)
        row["Vol 20d"] = a.vol_20d
        row["Vol 60d"] = a.vol_60d
        for f in var_fields:
            row[f"Δ {_VAR_LABEL[f]}"] = a.change[f]
        row["Δ Vol 20d"] = a.change["vol_20d"]
        row["Δ Vol 60d"] = a.change["vol_60d"]
        row["Latest return"] = a.latest_return
        row["Excess kurtosis"] = a.excess_kurtosis
        row["Obs"] = a.n_observations
        rows.append(row)
    return pd.DataFrame(rows).set_index("Ticker")


def _styled(table: pd.DataFrame):
    fmt = {}
    for col in table.columns:
        if col.startswith("Δ") or col == "Latest return":
            fmt[col] = "{:+.2%}"
        elif col == "Excess kurtosis":
            fmt[col] = "{:.1f}"
        elif col == "Obs":
            fmt[col] = "{:d}"
        else:
            fmt[col] = "{:.2%}"
    return table.style.format(fmt, na_rep="—")


def render_data_status(panel: MarketPanel, cfg: config_loader.RiskPilotConfig) -> None:
    lag = market_data.business_days_behind(panel.last_data_date, panel.as_of)
    cols = st.columns(4)
    cols[0].metric("As of", panel.as_of.isoformat())
    cols[1].metric(
        "Last data", panel.last_data_date.isoformat(),
        f"{lag} business day{'' if lag == 1 else 's'} behind",
        delta_color="off", delta_arrow="off",  # an annotation, not a change
    )  # fmt: skip
    cols[2].metric("Price rows", len(panel.adj_close))
    cols[3].metric("Fetched", panel.fetched_at.strftime("%Y-%m-%d %H:%M"))
    if market_data.is_stale(
        panel.last_data_date, panel.as_of, cfg.thresholds.cache.max_data_lag_business_days
    ):
        st.warning(f"Data is stale: last priced date {panel.last_data_date}, as_of {panel.as_of}.")
    if panel.unavailable:
        lines = "\n".join(f"- **{t}**: {why}" for t, why in panel.unavailable.items())
        st.warning(f"Unavailable tickers:\n{lines}")


def render_portfolio(p: PortfolioRisk, lag_days: int) -> None:
    """Row 1 (§13): portfolio cards. Deltas are `PortfolioRisk.change`, as is."""
    cols = st.columns(5)
    cols[0].metric(
        "Portfolio VaR 95% (historical)", f"{p.portfolio_var_95:.2%}",
        f"{p.change['portfolio_var_95']:+.2%} vs {lag_days}d ago", delta_color="inverse",
    )  # fmt: skip
    cols[1].metric(
        "VaR 95% (var-cov)", f"{p.portfolio_var_95_vcv:.2%}",
        f"divergence {p.vcv_divergence:+.2%}", delta_color="off", delta_arrow="off",
    )  # fmt: skip
    cols[2].metric("Portfolio VaR 99% (historical)", f"{p.portfolio_var_99:.2%}")
    cols[3].metric(
        "Portfolio vol (annualized)", f"{p.portfolio_vol:.2%}",
        f"{p.change['portfolio_vol']:+.2%}", delta_color="inverse",
    )  # fmt: skip
    cols[4].metric(
        "Diversification benefit", f"{p.diversification_benefit:.2%}",
        f"{p.change['diversification_benefit']:+.2%}",
    )  # fmt: skip
    if p.diversification_benefit < 0:
        st.warning(
            f"The historical diversification benefit is negative "
            f"({p.diversification_benefit:.2%}): the portfolio's VaR exceeds the weighted "
            "sum of its holdings' VaRs. Historical VaR is a quantile and isn't subadditive, "
            "so this can happen on correct data; it is a result, not an error."
        )
    if p.vcv_divergence > 0:
        st.caption(
            "Var-cov VaR is below historical VaR: the window's loss tail is heavier than a "
            "normal distribution with the same volatility (design §10.2)."
        )


def render_result(state: dict, cfg: config_loader.RiskPilotConfig, var_fields: list[str]) -> None:
    render_data_status(state["panel"], cfg)
    for err in state["errors"]:
        st.error(err)
    if "snapshot" not in state:
        return
    snap = state["snapshot"]
    lag = cfg.thresholds.direction_lag_days
    st.subheader("Portfolio")
    render_portfolio(snap.portfolio, lag)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Per-asset risk")
        st.caption(
            f"Historical VaR and volatility over the last {state['lookback_days']} trading "
            f"days (1-day VaR, loss as a positive fraction; volatility annualized). "
            f"Δ columns: change vs {lag} trading days earlier."
        )
        st.dataframe(_styled(asset_table(snap.per_asset, snap.portfolio.weights, var_fields)))
    with right:
        st.subheader("Correlation")
        st.caption(
            f"Mean pairwise correlation {snap.portfolio.mean_pairwise_corr:.2f} "
            f"({snap.portfolio.change['mean_pairwise_corr']:+.2f} vs {lag}d ago)."
        )
        st.dataframe(snap.portfolio.correlation_matrix.style.format("{:.2f}"))


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------


def _offline_probe(ticker: str) -> bool:
    """For filling the sidebar only. Run reloads with the real benchmark check."""
    return True


def main() -> None:
    st.set_page_config(page_title="RiskPilot", layout="wide")
    st.title("RiskPilot")

    try:
        base = config_loader.load_config(benchmark_probe=_offline_probe)
    except config_loader.ConfigError as e:
        st.error(f"Config error:\n\n{e}")
        return

    with st.sidebar:
        st.header("Portfolio")
        st.dataframe(
            pd.Series(base.portfolio.weights, name="Weight").to_frame().style.format("{:.0%}")
        )
        lookback = st.number_input(
            "Lookback (trading days)",
            min_value=max(risk.VOL_WINDOWS.values()),
            max_value=2520,
            value=base.portfolio.lookback_days,
            step=1,
        )
        conf_labels = {_VAR_LABEL[f]: f for f in risk.VAR_LEVELS}
        shown = st.multiselect("VaR confidence", list(conf_labels), default=list(conf_labels))
        point_in_time = st.checkbox("Point-in-time run", value=base.portfolio.as_of is not None)
        as_of = None
        if point_in_time:
            as_of = st.date_input(
                "As of", value=base.portfolio.as_of or dt.date.today(), max_value=dt.date.today()
            )
        run = st.button("Run", type="primary", key="run")

    var_fields = [conf_labels[label] for label in shown]

    if run:
        try:
            cfg = config_loader.load_config()  # full validation, incl. the benchmark probe
        except config_loader.ConfigError as e:
            st.error(f"Config error:\n\n{e}")
            return
        cfg = dataclasses.replace(
            cfg, portfolio=dataclasses.replace(cfg.portfolio, lookback_days=int(lookback))
        )
        with st.spinner("Fetching prices and computing risk…"):
            st.session_state[RESULT_KEY] = (run_pipeline(cfg, as_of), cfg)

    if RESULT_KEY not in st.session_state:
        st.info("Set the inputs in the sidebar and click **Run**.")
        return
    state, cfg = st.session_state[RESULT_KEY]
    render_result(state, cfg, var_fields)


main()
