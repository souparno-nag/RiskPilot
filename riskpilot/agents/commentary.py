"""The Commentary Writer (Design §12.2): JSON in, JSON out.

`writer_data` turns the run's deterministic results into the DATA block: the
snapshot, the backtest, the top anomalies per holding and, for each
investigated ticker, the investigation's **hypothesis, confidence,
terminated_by and evidence chain** (each tool's args and result values).
The Investigator's free-text ``reasoning`` is left out on purpose: it is the
model's own prose and can carry outside knowledge (both T5.3 live runs named
COVID-19, which no tool returned). Tool ``result_summary`` text is left out
too: ``result`` has the same figures, unrounded by prose.

Figures are written the way the commentary should quote them, so the writer
copies instead of converting: fractions as percentages with two decimals
("2.08%", changes signed "+0.11%"), counts as integers, correlations,
ratios, scores and p-values as plain numbers to four significant digits.
Every one is within the guardrail's tolerance of the true value (§10.5).

`write_commentary` makes the call (stage ``"commentary"``) and returns a
`CommentaryDraft`, or ``None`` with a message in ``errors``. A reply is
usable when it is a JSON object with a ``portfolio_summary`` string and a
``per_asset`` string for every holding (other keys are dropped and noted),
and each investigated ticker's section states its investigation's
hypothesis ("inconclusive" for an inconclusive one), and no section runs
past ``MAX_SENTENCES`` sentences or ``MAX_FIGURES`` figures (as the guardrail
reads them): the writer is asked to interpret a few figures, not to recite
DATA. An unusable reply is retried once, with the problems appended to the prompt. If the retry is
still unusable, a structurally valid draft is kept with the problem in
``errors`` (the guardrail and reviewer still see it); with none, the result
is ``None``. An adapter failure is not retried here: the adapter already
retried it (§12.1).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from riskpilot.core.anomaly import top_anomalies
from riskpilot.core.guardrail import PERCENT_RESULTS, figures, split_sentences, stated_hypotheses
from riskpilot.models import (
    AnomalyRecord,
    BacktestResult,
    Claim,
    CommentaryDraft,
    GuardrailReport,
    InvestigationResult,
    RiskSnapshot,
)

__all__ = [
    "Correction",
    "MAX_ATTEMPTS",
    "MAX_FIGURES",
    "MAX_SENTENCES",
    "correction_from",
    "failure_lines",
    "describe_failure",
    "length_problems",
    "PROMPT_PATH",
    "STAGE",
    "parse_reply",
    "prompt_values",
    "render_prompt",
    "unstated_hypotheses",
    "write_commentary",
    "writer_data",
]

STAGE = "commentary"  # the LLM adapter's per-stage label (§12.1)
MAX_ATTEMPTS = 2  # one retry on an unusable reply
# Section length (§12.2): the spec's "2–4 sentences", and a figure budget,
# since four sentences can still recite all of DATA (live run 1 quoted 12–23
# figures per section). Only the maxima are enforced: a short section on a
# quiet holding is not worth a retry.
MAX_SENTENCES = 4
MAX_FIGURES = 6
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "commentary.txt"
_PLACEHOLDER = re.compile(r"\{(\w+)\}")

_LONG_LIST = 10  # breach_dates and the like: the last 10 are enough to read
_PLAIN_HYPOTHESIS = {
    "idiosyncratic": "idiosyncratic",
    "market_wide": "market-wide",
    "regime_change": "a regime change",
    "data_artifact": "a data artifact",
    "inconclusive": "inconclusive",
}


class LLM(Protocol):
    """`LLMClient.call`'s shape: a response, or ``None`` after appending to ``errors``."""

    def call(self, prompt: Any, *, stage: str, errors: list[str] | None = None) -> Any: ...


# --------------------------------------------------------------------------
# DATA block
# --------------------------------------------------------------------------


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _pct(x: Any, signed: bool = False) -> str | None:
    if not _finite(x):
        return None
    return f"{x:+.2%}" if signed else f"{x:.2%}"


def _num(x: Any) -> int | float | None:
    """A plain number: ints as they are, floats to four significant digits."""
    if isinstance(x, bool):
        return x
    if not _finite(x):
        return None
    if isinstance(x, int):
        return x
    if abs(x) >= 1000:
        return round(x)
    return float(f"{x:.4g}")


def _evidence_value(key: str, v: Any) -> Any:
    if isinstance(v, (list, tuple)):
        items = list(v)[-_LONG_LIST:] if len(v) > _LONG_LIST else list(v)
        return [_evidence_value(key, x) for x in items]
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if _finite(v):
        return _pct(v) if key in PERCENT_RESULTS else _num(v)
    return None


def _investigation(inv: InvestigationResult) -> dict:
    evidence = []
    for call in inv.evidence_chain:
        entry: dict[str, Any] = {"tool": call.tool, "args": dict(call.args)}
        if call.error:
            entry["error"] = call.error
            message = (call.result_values or {}).get("message")
            if message:
                entry["message"] = message
        else:
            entry["result"] = {k: _evidence_value(k, v) for k, v in (call.result_values or {}).items()}
        evidence.append(entry)
    # No `reasoning`: the model's prose, which can carry outside knowledge.
    return {
        "hypothesis": inv.hypothesis,
        "confidence": inv.confidence,
        "terminated_by": inv.terminated_by,
        "evidence": evidence,
    }


def _backtest(bt: BacktestResult) -> dict:
    return {
        "confidence": _pct(bt.confidence),
        "expected_breach_rate": _pct(1 - bt.confidence),
        "n_days": bt.n_days,
        "n_breaches": bt.n_breaches,
        "expected_breaches": _num(bt.expected_breaches),
        "breach_rate": _pct(bt.breach_rate),
        "kupiec_p_value": _num(bt.p_value_uc),
        "christoffersen_p_value": _num(bt.p_value_ind),
        "breaches_independent": bt.independent,
        "status": bt.status,
        "low_power_warning": bt.low_power_warning,
        "note": bt.note,
    }


def _anomaly(r: AnomalyRecord) -> dict:
    return {
        "date": r.observed_on.isoformat(),
        "method": r.method,
        "metric": r.metric,
        "value": _pct(r.value, signed=True),
        "score": _num(r.score),
        "severity": r.severity,
        "agreement": r.agreement,
    }


def _weak(r: AnomalyRecord) -> bool:
    return r.severity == "low" and r.agreement != "both"


def writer_data(
    snapshot: RiskSnapshot,
    backtest: Mapping[str, BacktestResult] | None = None,
    anomalies: Iterable[AnomalyRecord] = (),
    investigations: Iterable[InvestigationResult] | Mapping[str, InvestigationResult] = (),
    *,
    escalated: Sequence[str] = (),
    top_n: int = 3,
    recent_since: date | None = None,
    context: Mapping[str, Any] | None = None,
) -> dict:
    """The DATA block as JSON-ready values (module docstring for the formats).

    With ``recent_since`` (the escalation recency cutoff), each holding's
    anomalies are split into ``recent_anomalies`` (observed on or after it)
    and ``earlier_anomalies`` (older, dated history), each ranked and capped
    at ``top_n``. Without it, one ``top_anomalies`` list as before.
    A window-wide "most severe anomaly" quoted on a calm day reads as current
    (eval run 20261206T092808Z), so the writer is told which is which.
    """
    invs = dict(investigations) if isinstance(investigations, Mapping) else {
        i.ticker: i for i in investigations
    }  # fmt: skip
    p = snapshot.portfolio
    tickers = list(snapshot.per_asset)
    corr = p.correlation_matrix
    pairs = {
        f"{a}-{b}": _num(corr.at[a, b])
        for i, a in enumerate(tickers)
        for b in tickers[i + 1 :]
        if a in corr.index and b in corr.columns
    }
    portfolio = {
        "var_95": _pct(p.portfolio_var_95),
        "var_99": _pct(p.portfolio_var_99),
        "var_95_parametric": _pct(p.portfolio_var_95_vcv),
        "parametric_divergence": _pct(p.vcv_divergence, signed=True),
        "volatility": _pct(p.portfolio_vol),
        "diversification_benefit": _pct(p.diversification_benefit),
        "mean_pairwise_correlation": _num(p.mean_pairwise_corr),
        "pairwise_correlation": pairs,
        "change": {
            k: (_num(v) if k == "mean_pairwise_corr" else _pct(v, signed=True))
            for k, v in p.change.items()
        },
    }
    anomalies = list(anomalies)
    if recent_since is None:
        top = top_anomalies(anomalies, top_n)
    else:
        # A low-severity flag from one detector alone is too weak to report
        # as news; it stays in the escalation and dashboard data.
        recent = top_anomalies(
            [r for r in anomalies if r.observed_on >= recent_since and not _weak(r)], top_n
        )
        earlier = top_anomalies([r for r in anomalies if r.observed_on < recent_since], top_n)
    per_asset = {}
    for t, a in snapshot.per_asset.items():
        entry: dict[str, Any] = {
            "weight": _pct(p.weights.get(t)),
            "var_95": _pct(a.var_95),
            "var_99": _pct(a.var_99),
            "vol_20d": _pct(a.vol_20d),
            "vol_60d": _pct(a.vol_60d),
            "latest_return": _pct(a.latest_return, signed=True),
            "excess_kurtosis": _num(a.excess_kurtosis),
            "n_observations": a.n_observations,
            "change": {k: _pct(v, signed=True) for k, v in a.change.items()},
            "backtest": _backtest(backtest[t]) if backtest and t in backtest else None,
            "escalated": t in escalated,
        }
        if recent_since is None:
            entry["top_anomalies"] = [_anomaly(r) for r in top if r.ticker == t]
        else:
            entry["recent_anomalies"] = [_anomaly(r) for r in recent if r.ticker == t]
            entry["earlier_anomalies"] = [_anomaly(r) for r in earlier if r.ticker == t]
        if t in invs:
            entry["investigation"] = _investigation(invs[t])
        if context:
            extra = dict(context["per_asset"].get(t, {}))
            fall = extra.pop("large_recent_fall", None)
            if fall:
                extra["large_recent_fall"] = {"date": fall[0], "return": _pct(fall[1], signed=True)}
            entry.update(extra)
        per_asset[t] = entry
    out = {"as_of": snapshot.as_of.isoformat(), "portfolio": portfolio, "per_asset": per_asset}
    if recent_since is not None:
        out["recent_since"] = recent_since.isoformat()
    if context:
        portfolio.update(context["portfolio"])
    return out


# --------------------------------------------------------------------------
# Self-correction (T6.4, design §10.5): the failed claims, back to the writer
# --------------------------------------------------------------------------


def _figure(v: float) -> str:
    return f"{v:.4g} ({v:.2%})" if abs(v) < 10 else f"{v:g}"


def describe_failure(c: Claim) -> str:
    """Why a claim failed, in words the writer can act on. Checks 4-5 carry
    a ``note``; checks 1-3 are described from the claim's fields."""
    who = c.asset or "the portfolio"
    if c.note:
        return c.note
    if c.status == "unverified_number":
        what = f" as {who}'s {c.metric}" if c.metric else ""
        return f"the figure {_figure(c.parsed_value)} is not in DATA{what}: quote the DATA figure or remove it"
    if c.status == "wrong_asset":
        return (
            f"the figure {_figure(c.parsed_value)} is {c.matched_field}, not {who}'s"
            f"{' ' + c.metric if c.metric else ''}: quote {who}'s own figure"
        )
    if c.status == "wrong_direction":
        said = "rose" if c.stated_direction == "up" else "fell"
        return f"says {c.metric} {said}, but {c.matched_field} has the opposite sign"
    return c.status


@dataclass(frozen=True)
class Correction:
    """One self-correction round: the writer's previous text and what failed."""

    attempt: int  # 1-based
    max_attempts: int
    previous: dict[str, str]  # the writer's sections of the text that failed
    failures: tuple[str, ...]  # one line per failed claim in those sections
    observation: str | None = None  # the reviewer's `commit` observation, if any

    def render(self) -> str:
        if self.failures:
            task = (
                "Your previous commentary failed an automatic fact check against DATA. Each\n"
                "failed claim is listed below with the reason. Rewrite the commentary: fix\n"
                "every failed claim by quoting the correct figure from DATA, correcting the\n"
                "direction, or removing the claim. Keep every sentence that is not listed.\n"
            )
            failures = "\nFAILED CLAIMS\n" + "".join(f"- {f}\n" for f in self.failures)
        else:  # only the reviewer's added observation failed
            task = (
                "Your sections passed an automatic fact check against DATA, but the text a\n"
                "reviewer added after them did not. Rewrite the commentary with the\n"
                "reviewer's point below worked in, and keep your other sentences.\n"
            )
            failures = ""
        return (
            f"\nCORRECTION {self.attempt} of {self.max_attempts}\n"
            f"{task}"
            "\nPREVIOUS COMMENTARY (section name → text)\n"
            f"{json.dumps(self.previous, indent=2, ensure_ascii=False)}\n"
            f"{failures}"
            + (
                "\nREVIEWER'S POINT\nA reviewer found this missing from your previous commentary:\n"
                f'"{self.observation}"\n'
                "Work it into the section it belongs to, in your own words and with DATA's\n"
                "figures, within the length limits.\n"
                if self.observation
                else ""
            )
        )


def failure_lines(report: GuardrailReport, sections: Mapping[str, str]) -> tuple[str, ...]:
    """One line per failed claim found in ``sections``: section, sentence,
    status and reason. A claim in none of them is left out."""
    lines: list[str] = []
    for c in report.claims:
        if c.status == "verified":
            continue
        section = next((k for k, text in sections.items() if c.sentence in text), None)
        if section is None:
            continue  # the reviewer's observation
        line = f'[{section}] "{c.sentence}": {c.status}: {describe_failure(c)}'
        if line not in lines:
            lines.append(line)
    return tuple(lines)


def correction_from(
    report: GuardrailReport,
    final: Mapping[str, str],
    tickers: Sequence[str],
    *,
    attempt: int,
    max_attempts: int,
    observation: str | None = None,
) -> Correction:
    """The correction for a failed ``report`` on the ``final`` text.

    Only the writer's sections go back (``portfolio_summary`` and the
    holdings, with any reviewer revisions in them); a failure in the
    reviewer's ``added_observation`` is left out, since the next draft is
    reviewed afresh. Each failed claim appears once, with its section.
    ``observation`` (the reviewer's accepted ``commit`` point) goes back as a
    point to work in: otherwise each new draft drops it and the reviewer adds
    it again, round after round (eval run 20261206T092808Z).
    """
    sections = {k: v for k, v in final.items() if k == "portfolio_summary" or k in tickers}
    return Correction(attempt, max_attempts, sections, failure_lines(report, sections), observation or None)


# --------------------------------------------------------------------------
# Prompt and reply
# --------------------------------------------------------------------------


def prompt_values(data: dict) -> dict[str, str]:
    """The placeholders the writer and reviewer prompts share: ``data``
    (the DATA block as JSON), ``escalated``, ``investigated`` (ticker and
    plain-word hypothesis) and ``tickers``."""
    escalated = [t for t, a in data["per_asset"].items() if a.get("escalated")]
    investigated = [
        f"{t} ({_PLAIN_HYPOTHESIS.get(a['investigation']['hypothesis'], a['investigation']['hypothesis'])})"
        for t, a in data["per_asset"].items()
        if "investigation" in a
    ]
    return {
        "data": json.dumps(data, indent=2),
        "escalated": ", ".join(escalated) or "none",
        "investigated": ", ".join(investigated) or "none",
        "tickers": ", ".join(data["per_asset"]),
    }


def render_prompt(
    data: dict,
    *,
    direction_lag_days: int,
    problems: Sequence[str] = (),
    correction: Correction | None = None,
) -> str:
    """The writer prompt from ``prompts/commentary.txt``.

    One pass over the ``{name}`` placeholders, so the JSON braces in the
    template and in DATA stay literal. A ``correction`` (T6.4) appends the
    previous commentary and its failed claims. ``problems`` (a rejected
    reply's) are appended for the retry.
    """
    values = {**prompt_values(data), "lag": str(direction_lag_days), "max_figures": str(MAX_FIGURES)}
    template = PROMPT_PATH.read_text(encoding="utf-8")
    prompt = _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)
    if correction is not None:
        prompt += correction.render()
    if problems:
        prompt += (
            "\nYOUR PREVIOUS REPLY WAS REJECTED:\n"
            + "\n".join(f"- {p}" for p in problems)
            + "\nReturn the complete JSON again, fixing these problems.\n"
        )
    return prompt


def parse_reply(parsed: Any, tickers: Sequence[str]) -> tuple[dict[str, str] | None, list[str]]:
    """(sections, notes): ``{"portfolio_summary": ..., "<TICKER>": ...}``, or
    ``None`` with the problems. Notes on a usable reply are what was dropped."""
    if not isinstance(parsed, dict):
        return None, ["the reply was not a JSON object"]
    problems = []
    summary = parsed.get("portfolio_summary")
    if not isinstance(summary, str) or not summary.strip():
        problems.append('"portfolio_summary" must be a non-empty string')
    per_asset = parsed.get("per_asset")
    if not isinstance(per_asset, dict):
        problems.append('"per_asset" must be an object keyed by ticker')
        per_asset = {}
    for t in tickers:
        text = per_asset.get(t)
        if not isinstance(text, str) or not text.strip():
            problems.append(f'"per_asset" needs a non-empty string for {t}')
    if problems:
        return None, problems
    extra = [k for k in per_asset if k not in tickers]
    notes = [f"dropped per_asset entries for non-holdings: {', '.join(map(str, extra))}"] if extra else []
    return {"portfolio_summary": summary.strip(), **{t: per_asset[t].strip() for t in tickers}}, notes


def unstated_hypotheses(
    sections: Mapping[str, str], investigations: Mapping[str, InvestigationResult]
) -> list[str]:
    """One problem per investigated ticker whose section doesn't state the
    investigation's hypothesis (as check 4 reads hypothesis terms)."""
    problems = []
    for t, inv in investigations.items():
        if t not in sections:
            continue
        text = sections[t]
        if inv.hypothesis == "inconclusive":
            ok = re.search(r"\binconclusive\b", text, re.I) is not None
        else:
            ok = inv.hypothesis in stated_hypotheses(text)
        if not ok:
            problems.append(
                f"the {t} section must state its investigation's hypothesis "
                f"({_PLAIN_HYPOTHESIS[inv.hypothesis]}) and cite its evidence"
            )
    return problems


def length_problems(sections: Mapping[str, str]) -> list[str]:
    """One problem per section over ``MAX_SENTENCES`` sentences or
    ``MAX_FIGURES`` figures, counted as the guardrail splits and reads them."""
    problems = []
    for key, text in sections.items():
        name = "portfolio summary" if key == "portfolio_summary" else f"{key} section"
        n_sentences, n_figures = len(split_sentences(text)), len(figures(text))
        if n_sentences > MAX_SENTENCES:
            problems.append(f"the {name} has {n_sentences} sentences: write 2–{MAX_SENTENCES}")
        if n_figures > MAX_FIGURES:
            problems.append(
                f"the {name} quotes {n_figures} figures: keep at most {MAX_FIGURES}, "
                "the ones that matter, and say what they mean"
            )
    return problems


def write_commentary(
    llm: LLM,
    data: dict,
    *,
    investigations: Iterable[InvestigationResult] | Mapping[str, InvestigationResult] = (),
    direction_lag_days: int,
    errors: list[str] | None = None,
    correction: Correction | None = None,
) -> CommentaryDraft | None:
    """Draft the commentary: a `CommentaryDraft`, or ``None`` after adding to ``errors``.

    With a ``correction`` (T6.4) the prompt carries the previous commentary
    and its failed claims, and the writer rewrites it."""
    errors = errors if errors is not None else []
    invs = dict(investigations) if isinstance(investigations, Mapping) else {
        i.ticker: i for i in investigations
    }  # fmt: skip
    tickers = list(data["per_asset"])
    best: CommentaryDraft | None = None
    best_problems: list[str] = []
    problems: list[str] = []
    prompt_tokens = completion_tokens = 0
    for _ in range(MAX_ATTEMPTS):
        prompt = render_prompt(
            data, direction_lag_days=direction_lag_days, problems=problems, correction=correction
        )
        response = llm.call(prompt, stage=STAGE, errors=errors)
        if response is None:
            break  # the adapter retried and reported it
        prompt_tokens += response.prompt_tokens or 0
        completion_tokens += response.completion_tokens or 0
        sections, notes = parse_reply(response.parsed, tickers)
        if sections is None:
            problems = notes
            continue
        best = CommentaryDraft(
            portfolio_summary=sections["portfolio_summary"],
            per_asset={t: sections[t] for t in tickers},
            model=response.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        problems = best_problems = unstated_hypotheses(sections, invs) + length_problems(sections)
        errors.extend(f"commentary: {n}" for n in notes)
        if not problems:
            return best
    if best is not None:
        errors.append("commentary: kept a draft with problems: " + "; ".join(best_problems))
        return best
    if problems:
        errors.append(f"commentary: no usable draft after {MAX_ATTEMPTS} attempts: " + "; ".join(problems))
    return None
