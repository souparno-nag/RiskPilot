"""RiskPilot dashboard (Design §13). Renders results; computes no risk numbers.

Run invokes the LangGraph pipeline (`riskpilot.graph`) and draws its state:
portfolio cards, the per-asset table (⚠ on escalated rows), the correlation
heatmap, the backtest panel, the investigation panel and the commentary with
its guardrail and reviewer badges. Every figure comes from ``riskpilot.core``
via that state; this file only arranges and formats them.

**Two modes** (§13):

- *Local* (default): Run uses the provider ``.env`` configures
  (`LLMClient.from_config`, claude-cli for the owner). Investigations,
  commentary, review and the guardrail run, under the whole-run budget from
  config (``investigator.whole_run_budget_seconds``). A run whose commentary
  was checked is saved to ``runs/`` (`adapters.run_store`) for the hosted demo.
- *Hosted* (``RISKPILOT_HOSTED=1``): no LLM client is built and no LLM call
  is made. The metrics are computed live; the commentary and investigations
  are the most recent stored run's, labelled with its date, provider and model.

**Streaming** (§17.1): the graph runs in a background thread
(`graph.stream.start_run`). While it runs, each section is drawn once as its
data arrives (metrics, then the backtest, then each investigation), and a
status box shows per-stage progress. At the budget the page stops waiting and
renders metrics only, with a timeout notice. When the run ends the result is
kept in ``st.session_state`` and the page reruns to draw the full panels;
later widget changes redraw it without rerunning the graph.

Rules from §13: ``@st.cache_data(ttl=3600)`` sits on the price fetch and
nothing else (never on an LLM stage); the pipeline runs only when Run is
clicked, never on load.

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

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from riskpilot.adapters import config_loader, investigation_log, llm, market_data, review_log, run_store  # noqa: E402
from riskpilot.core import risk  # noqa: E402
from riskpilot.graph import build, stream  # noqa: E402
from riskpilot.models import (  # noqa: E402
    AssetRisk,
    BacktestResult,
    GuardrailReport,
    InvestigationResult,
    MarketPanel,
    PortfolioRisk,
    ReviewVerdict,
)

RESULT_KEY = "riskpilot_result"
# After the budget, wait this long for the deterministic guardrail behind a
# reviewer that answered just in time; no LLM stage starts past the budget.
GRACE_SECONDS = 2.0

# Chart colours: validated pair (dataviz validator, light and dark surfaces).
RETURN_BLUE = "#257de0"
BREACH_RED = "#dc3c3d"  # status "critical": breaches are a failure state
DIVERGING = ["#2370cd", "#efefef", "#ec4647"]  # corr -1 → 0 (neutral gray) → +1

HYPOTHESIS = {
    "idiosyncratic": ("Idiosyncratic", "violet"),
    "market_wide": ("Market-wide", "blue"),
    "regime_change": ("Regime change", "orange"),
    "data_artifact": ("Data artifact", "gray"),
    "inconclusive": ("Inconclusive", "gray"),
}
STATUS_BADGE = {
    "calibrated": "✓ calibrated",
    "miscalibrated": "⚠ miscalibrated",
    "inconclusive": "? inconclusive",
}
STAGE_LABEL = {
    "fetch_data": "Market data",
    "refetch": "Market data (refetch)",
    "abort_run": "Run aborted",
    "compute_risk": "Risk metrics",
    "backtest_var": "VaR backtest",
    "zscore": "Anomaly scan (z-score)",
    "iforest": "Anomaly scan (isolation forest)",
    "merge_anomalies": "Anomalies merged",
    "select_escalations": "Escalation",
    "investigate": "Investigation",
    "write_commentary": "Commentary writer",
    "review_commentary": "Reviewer",
    "guardrail_check": "Guardrail",
}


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


def dashboard_fetch(
    cfg: config_loader.RiskPilotConfig, *, as_of: dt.date | None, refresh: bool = False
) -> MarketPanel:
    """The graph's fetch: Streamlit-cached, except the router's refetch.

    ``refresh=True`` (the single refetch, §11.1) skips both caches. It also
    clears the Streamlit one, so the next Run doesn't get back the panel
    that triggered the refetch.
    """
    if refresh:
        fetch_panel_cached.clear()
        return market_data.fetch_panel(cfg, as_of=as_of, refresh=True)
    return fetch_panel_cached(cfg, _cache_key(cfg, as_of), as_of)


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------


def pipeline_llm(cfg: config_loader.RiskPilotConfig, hosted: bool):
    """``(client, notice)``: the configured LLM client, or None and why.

    Hosted: never a client (no LLM call is made, §13). Local: the provider
    ``.env`` names; a configuration problem means no client, so the run is
    metrics-only and the commentary panel says why.
    """
    if hosted:
        return None, None
    client = llm.LLMClient.from_config(cfg)
    if client.problem:
        return None, f"LLM not configured: {client.problem}"
    return client, None


def run_pipeline(cfg: config_loader.RiskPilotConfig, as_of: dt.date | None, hosted: bool) -> dict:
    """Run the graph, drawing sections as they arrive; returns the result to keep.

    The result dict: ``state`` (the final, or partial, `RiskPilotState`),
    ``cfg``, ``hosted``, ``llm`` (provider/model text or None), ``llm_notice``,
    ``timeline``, ``elapsed_s``, ``timed_out`` (the page stopped waiting at
    the budget), ``usage`` (per-stage LLM usage), ``stored_path`` (where a
    local run was saved) and ``stored`` (hosted: the stored run shown).
    """
    client, notice = pipeline_llm(cfg, hosted)
    budget = build.budget_seconds(cfg) if client is not None else None
    handle = stream.start_run(
        cfg,
        as_of=as_of,
        fetch=dashboard_fetch,
        llm=client,
        investigation_log=investigation_log.InvestigationLog() if client is not None else None,
        review_log=review_log.ReviewLog() if client is not None else None,
        budget=budget,
    )
    until = None if handle.run_deadline is None else handle.run_deadline + GRACE_SECONDS
    board = ProgressBoard(budget, has_llm=client is not None)
    status = st.status("Running the risk pipeline…", expanded=True)
    with status:
        lines = st.empty()
    slots = {name: st.empty() for name in ("status", "portfolio", "backtest", "investigations")}
    drawn: set[str] = set()
    for event in handle.events(until=until):
        board.apply(event)
        lines.markdown(board.markdown())
        status.update(label=board.label())
        _draw_live(handle.view, cfg, slots, drawn)

    timed_out = not handle.finished
    state = handle.view
    if timed_out:
        board.timed_out(handle.elapsed())
        lines.markdown(board.markdown())
    status.update(label=board.final_label(handle.elapsed(), timed_out), state="error" if timed_out else "complete")

    result = {
        "state": state,
        "cfg": cfg,
        "hosted": hosted,
        "llm": client.describe() if client is not None else None,
        "llm_notice": notice,
        "timeline": list(handle.timeline),
        "elapsed_s": handle.elapsed(),
        "budget_s": budget,
        "timed_out": timed_out,
        "usage": llm.usage_by_stage(client.records) if client is not None else {},
        "stored_path": None,
        "stored": None,
        "run_error": None if handle.error is None else f"{type(handle.error).__name__}: {handle.error}",
    }
    if client is not None and not timed_out and run_store.storable(state):
        stored = run_store.from_state(
            state,
            provider=client.provider,
            model=(state.get("draft").model if state.get("draft") else None) or client.model,
            timeline=handle.timeline,
            elapsed_s=handle.elapsed(),
            usage=result["usage"],
        )
        result["stored_path"] = str(run_store.save(stored))
    if hosted and state.get("snapshot") is not None:
        result["stored"] = run_store.latest(as_of=state.get("as_of"))
    return result


def _draw_live(view: dict, cfg, slots: dict, drawn: set[str]) -> None:
    """Draw each section once, the first time its data is in ``view``. No
    widgets or charts here: the full page is drawn after the run."""
    if "status" not in drawn and view.get("panel") is not None:
        with slots["status"].container():
            render_data_status(view["panel"], cfg)
        drawn.add("status")
    if "portfolio" not in drawn and view.get("snapshot") is not None:
        with slots["portfolio"].container():
            st.subheader("Portfolio")
            render_portfolio(view["snapshot"].portfolio, cfg.thresholds.direction_lag_days, view)
        drawn.add("portfolio")
    if "backtest" not in drawn and view.get("backtest"):
        with slots["backtest"].container():
            st.subheader("VaR backtest")
            st.dataframe(backtest_table(view["backtest"]))
        drawn.add("backtest")
    invs = view.get("investigations") or []
    key = f"investigations:{len(invs)}"
    if invs and key not in drawn:
        with slots["investigations"].container():
            st.subheader("Investigations")
            for r in invs:
                label, _ = HYPOTHESIS.get(r.hypothesis, (r.hypothesis, "gray"))
                st.markdown(f"**{r.ticker}**: {label} ({r.confidence}), {termination(r)}")
        drawn.add(key)


class ProgressBoard:
    """Per-stage progress lines for the status box (§17.1), from stream events."""

    def __init__(self, budget: float | None, has_llm: bool = True):
        self.budget = budget
        self.has_llm = has_llm
        self.done: list[tuple[float, str]] = []
        self.investigating: dict[str, str] = {}
        self.current = "Fetching market data"

    def apply(self, event: stream.Event) -> None:
        if event.kind == "node":
            if event.node == "investigate":
                return  # reported by its progress events, per ticker
            self.done.append((event.elapsed_s, STAGE_LABEL.get(event.node, event.node)))
            self.current = {
                "fetch_data": "Computing risk metrics",
                "compute_risk": "Backtesting VaR",
                "backtest_var": "Scanning for anomalies",
                "merge_anomalies": "Selecting escalations",
                "select_escalations": (
                    "Finishing" if not self.has_llm
                    else "Investigating" if (event.data or {}).get("escalations") else "Writing commentary"
                ),
                "guardrail_check": "Checking the final text",
            }.get(event.node, self.current)
        elif event.kind == "progress":
            e = event.data
            if e.get("stage") == "investigate":
                t = e["ticker"]
                if e.get("done"):
                    r = e["result"]
                    label, _ = HYPOTHESIS.get(r.hypothesis, (r.hypothesis, "gray"))
                    self.investigating.pop(t, None)
                    self.done.append(
                        (event.elapsed_s, f"Investigation {t}: {label} ({r.confidence}), {termination(r)}")
                    )
                else:
                    hyp = e.get("hypothesis")
                    working = f", working hypothesis {hyp} ({e.get('confidence')})" if hyp else ""
                    self.investigating[t] = f"Investigating {t}: {e['tools']} of {e['max_tools']} tools called{working}"
                self.current = "; ".join(self.investigating.values()) or "Writing commentary"
            elif e.get("stage") == "write_commentary":
                n = e.get("attempt") or 0
                self.current = f"Correction round {n}: rewriting the commentary" if n else "Writing commentary"
            elif e.get("stage") == "review_commentary":
                self.current = "Reviewing the draft"
        elif event.kind == "error":
            self.current = f"Run failed: {event.data}"
        elif event.kind == "done":
            self.current = ""

    def timed_out(self, elapsed: float) -> None:
        self.current = f"Stopped waiting at the {self.budget:g} s run budget ({elapsed:.0f} s): metrics only"

    def label(self) -> str:
        return self.current or "Finishing"

    def final_label(self, elapsed: float, timed_out: bool) -> str:
        if timed_out:
            return f"Run budget ({self.budget:g} s) exhausted: metrics only"
        return f"Run complete in {elapsed:.1f} s"

    def markdown(self) -> str:
        lines = [f"- ✓ {label} · {t:.1f} s" for t, label in self.done]
        if self.current:
            lines.append(f"- … {self.current}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Rendering: metrics
# --------------------------------------------------------------------------

_VAR_LABEL = {name: f"VaR {round(c * 100)}%" for name, c in risk.VAR_LEVELS.items()}


def asset_table(
    per_asset: dict[str, AssetRisk],
    weights: dict[str, float],
    var_fields: list[str],
    escalated: list[str] = (),
) -> pd.DataFrame:
    """Lay the `AssetRisk` values out as rows. No arithmetic: values pass through."""
    rows = []
    for ticker, a in per_asset.items():
        row = {"Ticker": ticker, "Flag": "⚠ escalated" if ticker in escalated else ""}
        row["Weight"] = weights[ticker]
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
        if col == "Flag":
            continue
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


def render_portfolio(p: PortfolioRisk, lag_days: int, state: dict | None = None) -> None:
    """Row 1 (§13): portfolio cards. Deltas are `PortfolioRisk.change`, as is."""
    cols = st.columns(6)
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
    merged = (state or {}).get("merged_anomalies")
    if merged is None:
        cols[5].metric("Anomalies", "…")
    else:
        escalated = (state or {}).get("escalated_tickers")
        note = None if escalated is None else f"{len(escalated)} escalated"
        cols[5].metric("Anomalies", len(merged), note, delta_color="off", delta_arrow="off")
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


def correlation_heatmap(corr: pd.DataFrame) -> alt.Chart:
    """Diverging blue–gray–red on a fixed −1…+1 domain, value in each cell."""
    long = corr.rename_axis(index="row", columns="col").stack().rename("corr").reset_index()
    order = list(corr.index)
    base = alt.Chart(long).encode(
        x=alt.X("col:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("row:N", sort=order, title=None),
    )
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color(
            "corr:Q",
            scale=alt.Scale(domain=[-1, 0, 1], range=DIVERGING),
            legend=alt.Legend(title="Correlation"),
        ),
        tooltip=[alt.Tooltip("row:N", title="Asset"), alt.Tooltip("col:N", title="With"),
                 alt.Tooltip("corr:Q", title="Correlation", format=".2f")],
    )  # fmt: skip
    labels = base.mark_text(fontSize=12).encode(
        text=alt.Text("corr:Q", format=".2f"),
        color=alt.condition("abs(datum.corr) > 0.7", alt.value("white"), alt.value("#191919")),
    )
    return (cells + labels).properties(height=260)


# --------------------------------------------------------------------------
# Rendering: backtest
# --------------------------------------------------------------------------


def backtest_table(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Breaches against expected first, then the tests, then the badge (§13)."""
    rows = []
    for t, b in results.items():
        p_value = f"{b.p_value_uc:.3f}" + (" (low power)" if b.low_power_warning else "")
        rows.append({
            "Ticker": t,
            "Breaches": b.n_breaches,
            "Expected": f"{b.expected_breaches:.1f}",
            "Test days": b.n_days,
            "Kupiec p-value": p_value,
            "Independent": "yes" if b.independent else f"no (p {b.p_value_ind:.3f})",
            "Status": STATUS_BADGE.get(b.status, b.status),
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("Ticker")


def breach_chart(returns: pd.Series, breach_dates, lookback_days: int) -> alt.Chart:
    """The ticker's daily log returns over the test window, VaR breach days marked."""
    window = returns.dropna().iloc[-lookback_days:]
    frame = window.rename("ret").rename_axis("date").reset_index()
    breached = {pd.Timestamp(d) for d in breach_dates}
    frame["series"] = "Daily return"
    points = frame[frame["date"].isin(breached)].assign(series="VaR breach")
    colors = alt.Scale(domain=["Daily return", "VaR breach"], range=[RETURN_BLUE, BREACH_RED])
    line = alt.Chart(frame).mark_line(strokeWidth=1.5).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("ret:Q", title="Daily log return", axis=alt.Axis(format="%")),
        color=alt.Color("series:N", scale=colors, legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("ret:Q", title="Return", format="+.2%")],
    )  # fmt: skip
    dots = alt.Chart(points).mark_point(filled=True, size=64, shape="diamond", stroke="white", strokeWidth=2).encode(
        x="date:T",
        y="ret:Q",
        color=alt.Color("series:N", scale=colors),
        tooltip=[alt.Tooltip("date:T", title="Breach"), alt.Tooltip("ret:Q", title="Return", format="+.2%")],
    )  # fmt: skip
    return (line + dots).properties(height=240)


def render_backtest(state: dict) -> None:
    """Row 3 (§13): breaches vs expected first, p-value with the low-power caveat, badge."""
    results = state.get("backtest") or {}
    if not results:
        return
    st.subheader("VaR backtest")
    st.caption(
        "95% historical VaR, out of sample. Breaches against expected come first: with about "
        "25 expected breaches the Kupiec test has little power, so a p-value marked "
        "'low power' should be read with care (design §10.3)."
    )
    st.dataframe(backtest_table(results))
    notes = [f"**{t}**: {b.note}" for t, b in results.items() if b.note]
    if notes:
        st.caption("  \n".join(notes))
    returns = state.get("returns")
    if returns is not None:
        ticker = st.selectbox("Breach days for", list(results), key="breach_ticker")
        st.altair_chart(
            breach_chart(returns[ticker], results[ticker].breach_dates, state["lookback_days"]),
            width="stretch",
        )


# --------------------------------------------------------------------------
# Rendering: investigations and commentary
# --------------------------------------------------------------------------


def termination(r: InvestigationResult) -> str:
    return {
        "concluded": f"{r.n_iterations} tools · concluded",
        "iteration_cap": f"{r.n_iterations} tools · capped",
    }.get(r.terminated_by, f"{r.n_iterations} tools · stopped (timed out or failed)")


def _md(text: str) -> str:
    """Commentary as markdown, with ``$`` escaped (Streamlit reads it as LaTeX)."""
    return (text or "").replace("$", r"\$")


def render_investigation(r: InvestigationResult) -> None:
    label, color = HYPOTHESIS.get(r.hypothesis, (r.hypothesis, "gray"))
    with st.container(border=True):
        cols = st.columns([1, 2, 2, 3])
        cols[0].markdown(f"### {r.ticker}")
        with cols[1]:
            st.badge(label, color=color)
        cols[2].markdown(f"Confidence **{r.confidence}**")
        cols[3].markdown(termination(r))
        with st.expander(f"Evidence chain ({len(r.evidence_chain)} tool calls)"):
            if not r.evidence_chain:
                st.caption("No tool was called.")
            for i, call in enumerate(r.evidence_chain, 1):
                args = ", ".join(f"{k}={v}" for k, v in call.args.items())
                outcome = f"⚠ {call.error}: {call.result_summary}" if call.error else call.result_summary
                moved = " · changed the hypothesis" if call.changed_hypothesis else ""
                st.markdown(f"{i}. `{call.tool}({args})` → {_md(outcome)}{moved}")
        with st.expander("Investigator reasoning"):
            st.caption(
                "The model's own words. The commentary writer never sees them: they can carry "
                "outside knowledge no tool returned (design §12.2)."
            )
            st.markdown(_md(r.reasoning) or "_none_")


def render_investigations(state: dict, investigations, note: str | None = None) -> None:
    """Row 4 (§13): one card per investigation; escalated tickers without one are listed."""
    escalations = state.get("escalations") or []
    if not escalations and not investigations:
        return
    st.subheader("Investigations")
    if note:
        st.caption(note)
    done = {r.ticker for r in investigations}
    for r in investigations:
        render_investigation(r)
    pending = [e for e in escalations if e.ticker not in done]
    if pending:
        lines = "\n".join(f"- **{e.ticker}**: {e.source.replace('_', ' ')}, {e.priority} priority" for e in pending)
        st.markdown(f"Escalated, not investigated in this run:\n{lines}")


def guardrail_badge(report: GuardrailReport) -> tuple[str, str]:
    if report.passed:
        return f"✓ verified ({report.n_verified} claims)", "green"
    failed = len(report.claims) - report.n_verified
    return f"⚠ {failed} unverified claim{'s' if failed != 1 else ''}", "red"


def review_badge(review: ReviewVerdict | None) -> tuple[str, str]:
    if review is None:
        return "review unavailable", "gray"
    if review.inconclusive:
        return "⚠ review inconclusive", "orange"
    return {
        "affirm": ("✓ affirmed", "green"),
        "commit": ("✓ committed", "green"),
        "disagree": ("⚠ disagreement: revised", "orange"),
    }.get(review.verdict, (review.verdict, "gray"))


def claims_table(report: GuardrailReport) -> pd.DataFrame:
    rows = [
        {
            "Status": c.status,
            "Asset": c.asset or "portfolio",
            "Metric": c.metric or "",
            "Value": c.parsed_value,
            "Matched": c.matched_field or "",
            "Note": c.note or "",
            "Sentence": c.sentence,
        }
        for c in sorted(report.claims, key=lambda c: c.status == "verified")
    ]
    return pd.DataFrame(rows, columns=["Status", "Asset", "Metric", "Value", "Matched", "Note", "Sentence"])


def render_commentary(c: dict) -> None:
    """Row 5 (§13): badges, then the text, reviewer notes and guardrail detail.

    ``c`` holds the commentary fields of a live state or a stored run:
    ``final_commentary``, ``guardrail``, ``review``, ``correction_attempts``,
    ``correction_failed``, ``budget_exhausted``.
    """
    final, report = c.get("final_commentary"), c.get("guardrail")
    if c.get("budget_exhausted"):
        st.warning(f"{c['budget_exhausted']}.", icon="⏱️")
    if not final or report is None:
        st.info("No commentary for this run: the metrics above stand on their own.")
        return
    review = c.get("review")
    cols = st.columns(4)
    with cols[0]:
        label, color = guardrail_badge(report)
        st.badge(label, color=color)
    with cols[1]:
        label, color = review_badge(review)
        st.badge(label, color=color)
    attempts = c.get("correction_attempts") or 0
    if attempts:
        with cols[2]:
            st.badge(f"↻ corrected after {attempts} retr{'ies' if attempts != 1 else 'y'}", color="blue")
    if not report.passed:
        st.warning("The guardrail could not verify every claim: the text renders flagged.")
    if c.get("correction_failed"):
        st.warning(c["correction_failed"])

    st.markdown(_md(final.get("portfolio_summary", "")))
    for key, text in final.items():
        if key in ("portfolio_summary", "added_observation"):
            continue
        with st.expander(key, expanded=True):
            st.markdown(_md(text))
    if final.get("added_observation"):
        st.markdown(f"**Reviewer's added observation.** {_md(final['added_observation'])}")
    with st.expander("Reviewer notes"):
        if review is None:
            st.caption("The reviewer call failed; the draft renders unchanged.")
        else:
            st.markdown(f"**Verdict:** {review.verdict}" + (" (inconclusive)" if review.inconclusive else ""))
            st.markdown(_md(review.reasoning))
            if review.revised_sections:
                st.markdown("Revised sections: " + ", ".join(review.revised_sections))
    with st.expander("Guardrail detail"):
        st.dataframe(claims_table(report), hide_index=True)


def render_llm_half(result: dict) -> None:
    """Investigations and commentary: this run's, or (hosted) the stored run's."""
    state = result["state"]
    st.divider()
    if result["hosted"]:
        stored = result.get("stored")
        if stored is None:
            render_investigations(state, [])
            st.subheader("Commentary")
            st.info("Commentary is not generated in this demo, and no stored run is available yet.")
            return
        when = stored.run_at.strftime("%Y-%m-%d %H:%M UTC")
        banner = (
            f"Investigations and commentary come from a stored run for **{stored.as_of}**, made {when} "
            f"with **{stored.provider}** ({stored.model or 'default model'}). This demo makes no LLM "
            "calls; the metrics above are computed live."
        )
        st.info(banner)
        if stored.as_of != state.get("as_of"):
            st.warning(
                f"The stored run is for {stored.as_of}, not {state.get('as_of')}: its text describes "
                "that date's figures, not the ones above."
            )
        render_investigations({"escalations": []}, stored.investigations)
        st.subheader("Commentary")
        render_commentary({
            "final_commentary": stored.final_commentary,
            "guardrail": stored.guardrail,
            "review": stored.review,
            "correction_attempts": stored.correction_attempts,
            "correction_failed": stored.correction_failed,
            "budget_exhausted": stored.budget_exhausted,
        })  # fmt: skip
        return

    render_investigations(state, state.get("investigations") or [])
    st.subheader("Commentary")
    if result.get("timed_out"):
        st.warning(
            f"The {result['budget_s']:g} s run budget ran out before the commentary was checked: "
            "metrics only. Remaining LLM stages were abandoned.",
            icon="⏱️",
        )
        return
    if result.get("llm_notice"):
        st.info(f"{result['llm_notice']}. The metrics above stand on their own.")
        return
    render_commentary(state)
    if result.get("stored_path"):
        st.caption(f"Saved for the hosted demo: `{Path(result['stored_path']).name}` in `runs/`.")


WRITER_NOTE = "commentary: kept a draft with problems"


def writer_notes(state: dict) -> list[str]:
    """The writer's style-limit notes (a kept draft over the sentence or figure
    cap). They are not failures: the text still went through the reviewer and
    the guardrail, so they belong in Run details, not in red above the page."""
    return [e for e in state.get("errors") or [] if e.startswith(WRITER_NOTE)]


def render_run_details(result: dict) -> None:
    with st.expander("Run details"):
        for note in writer_notes(result.get("state") or {}):
            st.caption("Writer note: " + note.removeprefix("commentary: "))
        st.markdown(
            f"Mode: **{'hosted' if result['hosted'] else 'local'}** · LLM: {result['llm'] or 'none'} · "
            f"total {result['elapsed_s']:.1f} s"
            + (f" of a {result['budget_s']:g} s budget" if result.get("budget_s") else "")
        )
        if result["timeline"]:
            st.dataframe(
                pd.DataFrame(
                    [{"Stage": STAGE_LABEL.get(n, n), "Finished at (s)": round(t, 1)} for t, n in result["timeline"]]
                ),
                hide_index=True,
            )
        if result.get("usage"):
            st.dataframe(pd.DataFrame(result["usage"]).T)


def render_result(result: dict, var_fields: list[str]) -> None:
    state, cfg = result["state"], result["cfg"]
    if result.get("run_error"):
        st.error(f"The run failed: {result['run_error']}")
    if state.get("panel") is not None:
        render_data_status(state["panel"], cfg)
    notes = writer_notes(state)
    for err in state.get("errors") or []:
        # The budget message is shown in the commentary panel; writer notes
        # in Run details.
        if not err.startswith("run budget:") and err not in notes:
            st.error(err)
    if state.get("snapshot") is None:
        return
    snap = state["snapshot"]
    lag = cfg.thresholds.direction_lag_days
    st.subheader("Portfolio")
    render_portfolio(snap.portfolio, lag, state)

    # Full width: the table has 14 columns and was clipped beside the heatmap.
    st.subheader("Per-asset risk")
    st.caption(
        f"Historical VaR and volatility over the last {state['lookback_days']} trading "
        f"days (1-day VaR, loss as a positive fraction; volatility annualized). "
        f"Δ columns: change vs {lag} trading days earlier. ⚠ marks escalated holdings."
    )
    escalated = state.get("escalated_tickers") or []
    st.dataframe(
        _styled(asset_table(snap.per_asset, snap.portfolio.weights, var_fields, escalated)),
        width="stretch",
    )
    left, _ = st.columns([3, 2])
    with left:
        st.subheader("Correlation")
        st.caption(
            f"Mean pairwise correlation {snap.portfolio.mean_pairwise_corr:.2f} "
            f"({snap.portfolio.change['mean_pairwise_corr']:+.2f} vs {lag}d ago)."
        )
        st.altair_chart(correlation_heatmap(snap.portfolio.correlation_matrix), width="stretch")
        with st.expander("Table view"):
            st.dataframe(snap.portfolio.correlation_matrix.style.format("{:.2f}"))

    render_backtest(state)
    render_llm_half(result)
    render_run_details(result)


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------


def _offline_probe(ticker: str) -> bool:
    """For filling the sidebar only. Run reloads with the real benchmark check."""
    return True


def main() -> None:
    st.set_page_config(page_title="RiskPilot", layout="wide")
    st.title("RiskPilot")
    hosted = llm.is_hosted()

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
        if hosted:
            st.caption("Hosted demo: metrics are live; commentary comes from a stored run.")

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
        st.session_state[RESULT_KEY] = run_pipeline(cfg, as_of, hosted)
        st.rerun()  # draw the full page from the kept result

    if RESULT_KEY not in st.session_state:
        st.info("Set the inputs in the sidebar and click **Run**.")
        return
    render_result(st.session_state[RESULT_KEY], var_fields)


main()
