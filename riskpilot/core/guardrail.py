"""Guardrail checks 1–3: numbers, attribution, direction (Design §10.5).

Pure and deterministic: no LLM, no I/O. Regex, lookup and sign comparison.

The commentary is split into sections (``portfolio_summary`` and one per
ticker), sections into sentences, sentences into clauses. Every number left
after the ignore-list becomes a `Claim` of ``(asset, metric, value)``, and
every direction word tied to a metric with a ``change`` entry becomes a
claim of ``(asset, metric, direction)``. A number and a direction word in
the same clause about the same asset and metric merge into one claim.

**Ground truth** is flattened into `Fact`\\ s from the `RiskSnapshot`
(per-asset and portfolio values, ``change`` entries, weights, pairwise
correlations), the `BacktestResult`\\ s and the `AnomalyRecord`\\ s.
``n_breaches``, ``n_observations`` and ``n_days`` are counts, matched
exactly. Everything else matches with the hybrid tolerance
``|claim - truth| <= max(rel_tol·|truth|, abs_floor)``.

**Reading a number** (check 1). ``42.1%`` and ``42.1 pp`` → 0.421, ``45 bps``
→ 0.0045, ``1.6x`` → 1.6. A bare ``0.62`` or ``2.1`` is read as
written, and also ÷100 but only against a field that is a fraction (VaR,
volatility, a return, a rate, a weight), never a plain number (p-value,
statistic, correlation, ratio, score). Magnitudes are compared, because the
sign is usually in the words ("fell 2.3%", "a 2.1% loss"); an explicit ``-``/``+``
must also agree with the truth's sign. Not claims at all (the ignore-list):

- labels: the confidence in "95% VaR", "VaR at 99%", "95% confidence".
  A plain "VaR" in a sentence labelled "99% confidence"/"99% level" is
  the 99% VaR, and after a bare "at 99%" it is too ("VaR at 95% is 3.28%
  and at 99% is 5.25%");
- dates (``2020-03-18``, ``March 18, 2020``) and years 1900–2100;
- the annualization factor 252;
- window and duration phrasing: ``20-day``, ``60d``, ``20 sessions``,
  ``over 5 days``, ``3-month``. A count noun is never window phrasing, so
  "20 breaches", "504 observations" and "504 test days" are checked.

**Which metric** a number is about: a count noun right after it ("27
breaches", "504 observations", "504 test days") fixes it; otherwise a
metric word directly after it ("4.2σ", "25.2 expected", "42% volatility");
otherwise the nearest metric word before it in its clause, then after it in
the clause, then before it anywhere in the sentence. A metric inherited from
an earlier clause binds like any other: the figure must match that metric's
own value (a borrowed volatility takes the window its own clause names, as in
"38.5% over 60 days"). No metric word at all means any field of the asset may match.

**Which asset** (check 2): the nearest ticker or "portfolio" before the
number in its clause, then after it in the clause, then before it in the
sentence, then the section's own ticker (``per_asset`` carry-over), then
after it in the sentence; with none, the portfolio. A metric that exists
only at portfolio level (diversification benefit) is the portfolio's
whatever the asset; one that exists only per asset (kurtosis), mentioned
with no ticker, is unattributable (``asset=None``) and may match any asset.
A list of figures ("0.1, 0.2 and 0.3") after a list of as many holdings pairs
with them in order, and a count noun after the last one is every figure's
("24, 22 and 27 breaches").

**Verdict for a number**: it matches the asset's own value for that metric
(level or change) → ``verified``. Otherwise it matches another asset's (or
the portfolio's) value for the metric → ``wrong_asset``. Otherwise
``unverified_number``, even when it matches some other field of the same
asset: a value attached to the wrong metric is wrong. Figures the writer
derived itself (a prior level from a change, a ratio of two values) appear
nowhere in the data, so they are unverified by design.

**Direction** (check 3): a word from ``DIRECTION_UP``/``DIRECTION_DOWN``
(with inflections) is tied to the nearest metric word in its clause,
before it first ("volatility rose") then after ("rising volatility"). Its
truth is the sign of that asset's (or the portfolio's) ``change`` entry;
plain "volatility" means ``vol_20d``. Directions are checked only for
metrics with a ``change`` entry, and a negated word ("did not rise") is
skipped; neither can be verified against a sign.

**Evidence** (check 5): with ``investigations``, every numeric value in a
`ToolCall.result_values` of an investigated ticker is a fact too, at
``<TICKER>.evidence[i].<tool>.<key>``. A number that the snapshot doesn't
verify may be verified by the asset's own evidence (by any investigation's
when the asset is the portfolio), unless its metric is one no tool returns
(VaR, kurtosis, weight, diversification...). Another ticker's evidence →
``wrong_asset``. A number still unmatched in a sentence that speaks for an
investigation (an explanatory or hypothesis sentence, or one naming tool
evidence: benchmark, peers, volume, drawdown, baseline...) about an
investigated asset is ``uncited_evidence``, not ``unverified_number``. A
direction word in a clause naming tool evidence is about a tool result, so
check 3 (the snapshot's ``change``) doesn't judge it.

**Citing a figure the snapshot also has.** A figure can be within tolerance
of a snapshot value and still be the tool result the writer quoted: SPY's
"78.30%" volatility is within 1% of NVDA's +78.87% ``change.vol_20d``. In a
sentence that speaks for an investigation, a verified figure that is one of
the asset's tool results rounded to the precision written is matched to that
result, so the section cites it (check 4).

**Causal claims** (check 4), one claim per sentence that makes one, in
this order:

1. *Outside event.* A sentence naming something no data source in the
   system knows about fails (``unsupported_causal``) in either category,
   with or without a marker: a word from ``EVENT_WORDS`` (pandemic,
   earnings, tariffs...), or a capitalized word mid-sentence (``COVID-19``,
   ``Fed``, ``S&P``) that is not a holding, a name some tool returned (the
   benchmark, peers), a month, a weekday or one of the commentary's own
   terms (VaR, Kupiec...). Next to a move, naming an event is an implied
   cause, and the Investigator's ``reasoning`` is not a data source (that
   is where "COVID-19" came from in the T5.3 runs).
2. *Category B, explanatory.* An ``EXPLANATORY`` marker, or a hypothesis
   term ("idiosyncratic", "market-wide", "regime shift", "data error"...).
   Each holding named before it (else the section's ticker, else the
   portfolio) needs an investigation whose hypothesis the sentence states
   and doesn't contradict, and the same section has to cite a figure from
   that investigation's evidence chain. A hypothesis term after a negation
   in its clause ("not market-wide", "rather than a regime shift",
   "whether") is denied, not stated: denying the investigation's own
   hypothesis contradicts it. An ``inconclusive`` investigation supports
   no cause; a sentence about it that states none passes.
3. *Category A, relational.* A ``RELATIONAL`` marker ("as" only as a
   conjunction, not "as of", "such as", "as high as"...). The sentence
   splits at the markers (a leading marker's phrase ends at its comma), and
   every part must name data: a metric, a holding, or a figure (tool
   evidence words too, for an investigated asset). The figures and
   directions themselves are checks 1–3's.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from riskpilot.models import (
    AnomalyRecord,
    BacktestResult,
    Claim,
    GuardrailReport,
    InvestigationResult,
    RiskSnapshot,
)

__all__ = [
    "ABS_FLOOR",
    "EVENT_WORDS",
    "EXPLANATORY",
    "PERCENT_RESULTS",
    "RELATIONAL",
    "REL_TOL",
    "Fact",
    "evidence_facts",
    "figures",
    "ground_truth",
    "split_sentences",
    "stated_hypotheses",
    "verify_commentary",
]

REL_TOL = 0.01  # thresholds.yaml guardrail_rel_tol; the node passes the config value
ABS_FLOOR = 0.0005  # 0.05 percentage points (§10.5)
PORTFOLIO_SECTION = "portfolio_summary"

# The tool results that are fractions, which the writer's DATA shows as
# percentages (`agents.commentary`).
PERCENT_RESULTS = frozenset(
    "ticker_vol benchmark_vol benchmark_baseline_vol ticker_return benchmark_return "
    "vol_10d vol_20d vol_60d baseline_10d baseline_20d baseline_60d pattern_return pattern_vol "
    "analog_return analog_vol subsequent_20d_vol mean_outcome max_dd worst_single_day".split()
)
# Every fact metric that is a fraction (``change.`` and ``evidence.`` aside).
_FRACTIONS = frozenset(
    "var_95 var_99 vol_20d vol_60d latest_return weight breach_rate expected_breach_rate "
    "portfolio_var_95 portfolio_var_99 portfolio_var_95_vcv vcv_divergence portfolio_vol "
    "diversification_benefit anomaly.return anomaly.vol_20d".split()
)


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Fact:
    asset: str | None  # None = the portfolio
    metric: str
    value: float
    path: str  # where it came from, reported as Claim.matched_field
    exact: bool = False  # counts: equality, not tolerance

    @property
    def fraction(self) -> bool:
        """Whether a percentage can mean this value. P-values, statistics,
        correlations, ratios, scores and counts are plain numbers."""
        if self.metric.startswith("evidence."):
            key = self.metric[len("evidence.") :]
            return key in PERCENT_RESULTS or key == "worst_day_share"
        return self.metric.removeprefix("change.") in _FRACTIONS


_ASSET_FIELDS = ("var_95", "var_99", "vol_20d", "vol_60d", "latest_return", "excess_kurtosis")
_PORTFOLIO_FIELDS = (
    "portfolio_var_95",
    "portfolio_var_99",
    "portfolio_var_95_vcv",
    "vcv_divergence",
    "portfolio_vol",
    "diversification_benefit",
    "mean_pairwise_corr",
)
_BACKTEST_FIELDS = ("expected_breaches", "breach_rate", "lr_uc", "p_value_uc", "lr_ind", "p_value_ind")
_BACKTEST_COUNTS = ("n_days", "n_breaches")


def ground_truth(
    snapshot: RiskSnapshot,
    backtest: Mapping[str, BacktestResult] | None = None,
    anomalies: Sequence[AnomalyRecord] = (),
) -> list[Fact]:
    """Every figure the writer's DATA block holds, as `Fact`\\ s. Non-finite
    values are left out: nothing can legitimately cite them."""
    facts: list[Fact] = []

    def add(asset, metric, value, path, exact=False):
        if value is not None and math.isfinite(float(value)):
            facts.append(Fact(asset, metric, float(value), path, exact))

    for t, a in snapshot.per_asset.items():
        for m in _ASSET_FIELDS:
            add(t, m, getattr(a, m), f"{t}.{m}")
        add(t, "n_observations", a.n_observations, f"{t}.n_observations", exact=True)
        for k, v in a.change.items():
            add(t, f"change.{k}", v, f"{t}.change.{k}")

    p = snapshot.portfolio
    for m in _PORTFOLIO_FIELDS:
        add(None, m, getattr(p, m), f"portfolio.{m}")
    for k, v in p.change.items():
        add(None, f"change.{k}", v, f"portfolio.change.{k}")
    for t, w in p.weights.items():
        add(t, "weight", w, f"portfolio.weights.{t}")
    corr = p.correlation_matrix
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            path = f"portfolio.correlation_matrix.{a}.{b}"
            add(a, "correlation", corr.at[a, b], path)
            add(b, "correlation", corr.at[a, b], path)

    for t, bt in (backtest or {}).items():
        for m in _BACKTEST_FIELDS:
            add(t, m, getattr(bt, m), f"{t}.backtest.{m}")
        for m in _BACKTEST_COUNTS:
            add(t, m, getattr(bt, m), f"{t}.backtest.{m}", exact=True)
        # The nominal rate the backtest tests against: 5% for a 95% VaR.
        add(t, "expected_breach_rate", 1 - bt.confidence, f"{t}.backtest.expected_breach_rate")

    for r in anomalies:
        kind = "return" if r.metric in ("return", "multivariate") else r.metric
        where = f"{r.ticker}.anomalies[{r.observed_on.isoformat()}/{r.method}/{r.metric}]"
        add(r.ticker, f"anomaly.{kind}", r.value, f"{where}.value")
        add(r.ticker, "anomaly.score", r.score, f"{where}.score")
    return facts


def evidence_facts(investigations: Mapping[str, InvestigationResult]) -> dict[str, list[Fact]]:
    """Every numeric value the tools returned, per investigated ticker
    (check 5). Lists give one fact per item; ints (counts, durations) match
    exactly. Bools, strings and error results carry no figure."""
    out: dict[str, list[Fact]] = {}
    for t, inv in investigations.items():
        facts = out.setdefault(t, [])
        for i, call in enumerate(inv.evidence_chain):
            if call.error:
                continue
            for key, v in (call.result_values or {}).items():
                base = f"{t}.evidence[{i}].{call.tool}.{key}"
                items = list(enumerate(v)) if isinstance(v, (list, tuple)) else [(None, v)]
                for j, x in items:
                    if isinstance(x, bool) or not isinstance(x, (int, float)):
                        continue
                    if math.isfinite(float(x)):
                        path = base if j is None else f"{base}[{j}]"
                        facts.append(Fact(t, f"evidence.{key}", float(x), path, isinstance(x, int)))
    return out


def _evidence_names(investigations: Mapping[str, InvestigationResult]) -> set[str]:
    """Ticker-like strings the tools returned (the benchmark, the peers): the
    writer may name them."""
    names: set[str] = set()
    for inv in investigations.values():
        for call in inv.evidence_chain:
            for v in [*call.args.values(), *(call.result_values or {}).values()]:
                for x in v if isinstance(v, (list, tuple)) else [v]:
                    if isinstance(x, str) and re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,9}", x):
                        names.add(x)
    return names


# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Family:
    """A metric as the text names it, and the facts it may match."""

    name: str
    pattern: re.Pattern
    asset: tuple[str, ...]  # fact metrics for a ticker
    portfolio: tuple[str, ...]  # fact metrics for the portfolio
    asset_change: str | None = None  # change key for direction claims
    portfolio_change: str | None = None


def _fam(name, pattern, asset=(), portfolio=(), asset_change=None, portfolio_change=None):
    return _Family(name, re.compile(pattern, re.I), asset, portfolio, asset_change, portfolio_change)


_VAR = r"(?:var|value[- ]at[- ]risk)"


def _var_level(level: str) -> str:
    return (
        rf"\b{level}(?:\.0+)?\s*%\s*{_VAR}\b"
        rf"|\b{_VAR}\s*(?:\(\s*|at\s+(?:the\s+)?){level}(?:\.0+)?\s*%?(?:\s*\)|\s+(?:confidence|level))?"
        rf"|\b{_VAR}\s+{level}(?:\.0+)?\s*%"
        rf"|\bvar_?{level}\b|\b{level}th[- ]percentile\b"
    )


# Ordered most specific first: an earlier family's match masks later ones.
_FAMILIES: tuple[_Family, ...] = (
    _fam("var_99", _var_level("99"), ("var_99", "change.var_99"), ("portfolio_var_99",), "var_99"),
    _fam(
        "vcv",
        rf"\b(?:parametric|variance[- ]covariance|var[- ]?cov|vcv)\b(?:\s+(?:95\s*%\s*)?{_VAR}\b)?",
        (),
        ("portfolio_var_95_vcv",),
    ),
    _fam(
        "var_95",
        _var_level("95") + rf"|\b{_VAR}\b",
        ("var_95", "change.var_95"),
        ("portfolio_var_95", "change.portfolio_var_95"),
        "var_95",
        "portfolio_var_95",
    ),
    _fam(
        "confidence",
        r"\b9[59](?:\.0+)?\s*%\s*(?:confidence|level)\b|\bconfidence(?:\s+level)?(?:\s+of)?\s+9[59](?:\.0+)?\s*%",
    ),
    _fam("divergence", r"\b(?:vcv[_ ])?divergence\b", (), ("vcv_divergence",)),
    _fam("breach_rate", r"\b(?:breach|exceedance)[_ ]rates?\b", ("breach_rate", "expected_breach_rate")),
    _fam(
        "expected",
        r"\bexpected(?:[_ ]breaches|\s+exceedances)?\b",
        ("expected_breaches", "expected_breach_rate"),
    ),
    _fam(
        "breaches",
        r"\bbreach(?:es|ed)?\b|\bexceedances?\b|\bn_breaches\b",
        ("n_breaches", "expected_breaches", "breach_rate"),
    ),
    _fam("test_days", r"\btest(?:ing)?[- ]days?\b|\bn_days\b|\btest\s+period\b", ("n_days",)),
    _fam("observations", r"\bobservations?\b|\bn_observations\b", ("n_observations",)),
    _fam("kupiec", r"\bkupiec\b", ("p_value_uc", "lr_uc")),
    _fam("christoffersen", r"\bchristoffersen\b|\bindependence\s+test\b", ("p_value_ind", "lr_ind")),
    _fam("p_value", r"\bp[- ]?values?\b|\bp(?=\s*[=<>]|\s+0?\.\d)", ("p_value_uc", "p_value_ind")),
    _fam("lr", r"\blikelihood[- ]ratios?\b|\blr(?:_uc|_ind)?\b", ("lr_uc", "lr_ind")),
    _fam(
        "vol_60d",
        r"\bvol_60d\b|\b60[- ]?(?:day|d|session)\s+(?:\w+\s+){0,2}?vol(?:atility)?\b",
        ("vol_60d", "change.vol_60d"),
        ("portfolio_vol", "change.portfolio_vol"),
        "vol_60d",
        "portfolio_vol",
    ),
    _fam(
        "vol_20d",
        r"\bvol_20d\b|\b20[- ]?(?:day|d|session)\s+(?:\w+\s+){0,2}?vol(?:atility)?\b",
        ("vol_20d", "change.vol_20d", "anomaly.vol_20d"),
        ("portfolio_vol", "change.portfolio_vol"),
        "vol_20d",
        "portfolio_vol",
    ),
    _fam(
        "vol",
        r"\bvol(?:atility|atilities)?\b",
        ("vol_20d", "vol_60d", "change.vol_20d", "change.vol_60d", "anomaly.vol_20d"),
        ("portfolio_vol", "change.portfolio_vol"),
        "vol_20d",
        "portfolio_vol",
    ),
    _fam("kurtosis", r"\b(?:excess\s+)?kurtosis\b|\bfat[- ]tail(?:ed|s)?\b", ("excess_kurtosis",)),
    _fam(
        "diversification",
        r"\bdiversification(?:[_ ]benefit)?\b",
        (),
        ("diversification_benefit", "change.diversification_benefit"),
        None,
        "diversification_benefit",
    ),
    _fam(
        "correlation",
        r"\b(?:mean|average|avg)\s+(?:pairwise\s+)?correlations?\b|\bpairwise\s+correlations?\b"
        r"|\bmean_pairwise_corr\b|\bcorrelations?\b|\bcorrelated\b",
        ("correlation",),
        ("mean_pairwise_corr", "change.mean_pairwise_corr"),
        None,
        "mean_pairwise_corr",
    ),
    _fam("weight", r"\bweight(?:ing|ed|s)?\b|\ballocation\b", ("weight",)),
    _fam(
        "zscore",
        r"\bz[- ]?scores?\b|σ|\bsigmas?\b|\bstandard\s+deviations?\b"
        r"|\b(?:(?:anomaly|isolation[- ]forest|iforest)\s+)?scores?\b",
        ("anomaly.score",),
    ),
    _fam("return", r"\b(?:log\s+)?returns?\b|\bmoves?\b|\bmoved\b", ("latest_return", "anomaly.return")),
)

# Counts: a noun right after the number fixes the metric, matched exactly.
_COUNT_NOUNS = (
    (re.compile(rf"\s*(?:{_VAR}\s+)?(?:breach(?:es)?|exceedances?|violations?)\b", re.I), "n_breaches"),
    (re.compile(r"\s*observations?\b", re.I), "n_observations"),
    (re.compile(r"\s*test(?:ing)?\s+days?\b", re.I), "n_days"),
)

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_IGNORE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b"  # ISO dates
    rf"|\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b"  # March 18, 2020
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}(?:,?\s+\d{{4}})?\b"  # 18 March 2020
    r"|\b\d+(?:\.\d+)?(?:\s*-\s*|\s+)?(?:trading[- ])?(?:day|d|session|week|month|year)s?\b"  # windows
    r"(?!\s+tested)"
    r"|\b[A-Za-z]+-\d+\b",  # names, not figures: COVID-19
    re.I,
)

_NUMBER = re.compile(
    r"(?<![\w.])(?P<sign>[-+−](?=\d|\.\d))?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<unit>\s*%|\s*percentage\s+points?\b|\s*pp\b|\s*basis\s+points?\b|\s*bps?\b|\s*[x×](?![a-z]))?",
    re.I,
)

_ASSET_WORD = re.compile(r"\bportfolio\b", re.I)

DIRECTION_UP = (
    "rose rise rises rising risen increased increase increases increasing spiked spike spikes "
    "spiking jumped jump jumps jumping climbed climb climbs climbing widened widen widens "
    "widening elevated"
).split()
DIRECTION_DOWN = (
    "fell fall falls falling fallen declined decline declines declining dropped drop drops "
    "dropping narrowed narrows narrowing eased ease eases easing compressed compresses compressing"
).split()
_DIRECTION = re.compile(rf"\b({'|'.join(DIRECTION_UP + DIRECTION_DOWN)})\b", re.I)
_NEGATION = re.compile(r"\b(?:not|no|never|neither|nor)\b|n't\b", re.I)
# "rise in <metric>", "fall of the <metric>": the metric right after names the direction's subject.
_NOUN_DIRECTION = re.compile(r"\s+(?:in|of)\s+(?:(?:the|its|their|portfolio|mean|pairwise)\s+)*", re.I)

_CLAUSE_BREAK = re.compile(
    r",(?!\d)|;|:|—|–|\s-\s|\(|\)"
    r"|\b(?:and|but|while|whereas|as|although|though|with|versus|vs\.?|than|compared\s+(?:with|to))\b",
    re.I,
)
_ABBREVIATIONS = ("vs.", "e.g.", "i.e.", "approx.", "etc.", "cf.")

# Check 4 markers (§10.5). EXPLANATORY claims a cause; RELATIONAL only
# places two things side by side.
EXPLANATORY = (
    "due to", "driven by", "because of", "as a result of", "caused by", "on the back of",
    "in response to", "because", "owing to", "thanks to", "triggered by", "sparked by",
    "fueled by", "fuelled by", "spurred by", "prompted by", "attributable to", "attributed to",
    "explained by", "stemming from", "resulting from", "result of",
)  # fmt: skip
RELATIONAL = (
    "as", "reflecting", "consistent with", "alongside", "in line with", "accompanied by",
    "amid", "amidst", "coinciding with",
)  # fmt: skip


def _phrases(words: Sequence[str]) -> re.Pattern:
    alts = sorted((w.replace(" ", r"\s+") for w in words), key=len, reverse=True)
    return re.compile(rf"\b(?:{'|'.join(alts)})\b", re.I)


_EXPLANATORY = _phrases(EXPLANATORY)
_RELATIONAL = _phrases(RELATIONAL)
# "as" that is not the conjunction: "as of", "such as", "as high as", ...
_NOT_RELATIONAL = re.compile(
    r"\bas\s+(?:of|at|well\s+as|a\s+result|expected|a\s+(?:whole|share|percentage|fraction|ratio))\b"
    r"|\bsuch\s+as\b|\bas\s+\w+(?:\s+\w+)?\s+as\b"
    r"|\bas\s+(?:high|low|large|small|much|many|great|big|wide|elevated|volatile|well|far|long)\b"
    r"|\b(?:same|known|defined|measured|expressed|computed|calculated|reported|shown|stated"
    r"|written|annuali[sz]ed|labell?ed|seen|viewed|classified|flagged|treated|counted|marked"
    r"|listed|rated|described|characteri[sz]ed|considered|identified|regarded)\s+as\b",
    re.I,
)

# The Investigator's hypotheses as commentary words them.
_HYPOTHESES = (
    ("idiosyncratic", r"\bidiosyncratic\b|\b(?:stock|company|firm|name|issuer|asset|ticker)[- ]specific\b"
                      r"|\bspecific\s+to\b"),
    ("market_wide", r"\bmarket[-_ ]wide\b|\bbroad[- ](?:market|based)\b|\b(?:sector|industry)[- ]wide\b"
                    r"|\bmarket[- ]driven\b"),
    ("regime_change", r"\bregimes?\b|\bregime_change\b|\bstructural\b"),
    ("data_artifact", r"\bdata[-_ ](?:artifact|artefact|error|issue|problem|glitch|quality)s?\b"
                      r"|\bbad\s+(?:print|tick)s?\b|\bstale\s+(?:price|data)s?\b|\bspurious\b"),
)  # fmt: skip
_HYPOTHESIS = [(name, re.compile(p, re.I)) for name, p in _HYPOTHESES]
# A hypothesis after one of these in its clause is denied, not stated.
_DENIAL = re.compile(
    r"\b(?:not|no|never|neither|nor|unlike|whether|rule[sd]?\s+out|ruling\s+out|instead\s+of)\b|n't\b",
    re.I,
)
_DENIED_BEFORE = re.compile(
    r"\b(?:than|instead\s+of|unlike|not|nor)\s+(?:(?:an?|the|any|purely|simply|merely|just)\s+)*$",
    re.I,
)

# Words that name an outside event: nothing in the system's data knows them.
EVENT_WORDS = (
    "covid", "covid-19", "coronavirus", "pandemic", "epidemic", "virus", "lockdown", "lockdowns",
    "outbreak", "vaccine", "vaccines", "federal reserve", "central bank", "central banks", "fomc",
    "rate hike", "rate hikes", "rate cut", "rate cuts", "rate decision", "interest rate",
    "interest rates", "monetary policy", "fiscal policy", "inflation", "cpi", "gdp", "payrolls",
    "jobs report", "unemployment", "recession", "stimulus", "bailout", "earnings", "guidance",
    "revenue", "revenues", "profit warning", "eps", "quarterly results", "tariff", "tariffs",
    "trade war", "sanctions", "war", "wars", "invasion", "geopolitical", "geopolitics",
    "election", "elections", "merger", "acquisition", "takeover", "buyback", "buybacks",
    "dividend", "dividends", "lawsuit", "litigation", "antitrust", "regulator", "regulators",
    "regulatory", "regulation", "downgrade", "downgraded", "downgrades", "upgrade", "upgraded",
    "upgrades", "analyst", "analysts", "news", "headline", "headlines", "announcement",
    "announced", "rumor", "rumors", "rumour", "rumours", "speculation", "panic", "fear", "fears",
    "sentiment", "oil price", "oil prices", "opec", "crisis", "crises", "supply chain",
)  # fmt: skip
_EVENT = _phrases(EVENT_WORDS)
_EVENT_CASED = re.compile(r"\bFed\b")  # lower-case "fed" is a verb
# Capitalized words the commentary may use mid-sentence.
_OWN_TERMS = frozenset(
    "var value-at-risk cvar es vcv lr uc kupiec christoffersen isolation forest iforest z-score "
    "p&l ytd mtd q1 q2 q3 q4 h1 h2 i n a value risk at expected shortfall conditional "
    "investigator investigation reviewer guardrail backtest "
    "january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec "
    "monday tuesday wednesday thursday friday saturday sunday".split()
)
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9&]*(?:[.'’\-][A-Za-z0-9&]+)*")
_PHRASE_START = ':;(—–"“‘'
# "0.7772 (AAPL-MSFT)": a ticker, or pair, in brackets right after a figure names its asset.
_TICKERS_AFTER = re.compile(r"\s*\(\s*([A-Z][A-Z0-9.]*(?:\s*[-/–]\s*[A-Z][A-Z0-9.]*)?)\s*\)")
_VAR_SENTENCE = re.compile(rf"{_VAR}|\bconfidence\b", re.I)

# Words that point at the Investigator's tool results (check 5).
_EVIDENCE_WORDS = re.compile(
    r"\b(?:benchmark|peers?|peer\s+group|volume|drawdowns?|analog(?:ue)?s?|baselines?|investigation"
    r"|investigator|tools?|clustered|clustering|consecutive|persistence)\b",
    re.I,
)
# Metrics no tool returns: a number read as one is checked on the snapshot only.
_EVIDENCE_FAMILIES = frozenset(
    {"vol", "vol_20d", "vol_60d", "correlation", "return", "breaches", "expected", "test_days",
     "p_value", "christoffersen"}
)  # fmt: skip
# A count noun read as one of these may match these tool result counts.
_EVIDENCE_COUNTS = {
    "n_breaches": ("n_breaches", "breaches_last_20d", "max_consecutive"),
    "n_days": ("n_days", "duration_days"),
}
# What counts as naming data in a relational part: any metric but the move
# words and the confidence label.
_DATA_FAMILIES = tuple(f for f in _FAMILIES if f.name not in ("return", "confidence"))
# Plus the return word, and the backtest's and anomaly scan's own findings.
_DATA_WORDS = re.compile(
    r"\b(?:log\s+)?returns?\b|\b(?:mis)?calibrat\w*|\bbacktest\w*|\bindependen\w*"
    r"|\banomal\w*|\boutliers?\b",
    re.I,
)


# --------------------------------------------------------------------------
# Text structure
# --------------------------------------------------------------------------


def _sentences(text: str) -> list[str]:
    out, start = [], 0
    for m in re.finditer(r"[.!?]+\s+", text):
        word = text[: m.start() + 1].rsplit(None, 1)[-1].lower()
        if word in _ABBREVIATIONS:
            continue
        out.append(text[start : m.end()].strip())
        start = m.end()
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def split_sentences(text: str) -> list[str]:
    """The sentences of ``text`` as every check reads them."""
    return _sentences(text or "")


# A bare "95%" / "99%" is a confidence label: DATA writes figures with decimals.
_LEVEL_LABEL = re.compile(r"9[59]\s*%")


def figures(text: str) -> list[str]:
    """The figures quoted in ``text``: every number the checks would read,
    minus dates, windows ("20-day"), names ("COVID-19") and bare 95%/99%
    confidence labels. The writer's figure budget (§12.2) counts these."""
    text = text or ""
    ignored = [(m.start(), m.end()) for m in _IGNORE.finditer(text)]
    return [
        m.group(0).strip()
        for m in _NUMBER.finditer(text)
        if not _masked(m.start(), m.end(), ignored) and not _LEVEL_LABEL.fullmatch(m.group(0).strip())
    ]


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    value: object  # a _Family, or a ticker / None (portfolio) for asset mentions


def _masked(start: int, end: int, taken: list[tuple[int, int]]) -> bool:
    return any(start < e and s < end for s, e in taken)


_PLAIN_VAR = re.compile(rf"{_VAR}", re.I)
_BY_NAME = {f.name: f for f in _FAMILIES}


def _metric_mentions(s: str) -> tuple[list[_Span], list[tuple[int, int]]]:
    mentions: list[_Span] = []
    taken: list[tuple[int, int]] = []
    for fam in _FAMILIES:
        for m in fam.pattern.finditer(s):
            if not _masked(m.start(), m.end(), taken):
                mentions.append(_Span(m.start(), m.end(), fam))
                taken.append((m.start(), m.end()))
    # "At the 99% level, VaR is ...": a plain VaR takes the sentence's level.
    if any(x.value.name == "confidence" and "99" in s[x.start : x.end] for x in mentions):
        mentions = [
            _Span(x.start, x.end, _BY_NAME["var_99"])
            if x.value.name == "var_95" and _PLAIN_VAR.fullmatch(s[x.start : x.end])
            else x
            for x in mentions
        ]
    return sorted(mentions, key=lambda x: x.start), taken


def _asset_mentions(s: str, tickers: Sequence[str]) -> list[_Span]:
    spans = [_Span(m.start(), m.end(), None) for m in _ASSET_WORD.finditer(s)]
    if tickers:
        pat = re.compile(r"\b(" + "|".join(map(re.escape, tickers)) + r")\b")
        spans += [_Span(m.start(), m.end(), m.group(1)) for m in pat.finditer(s)]
    return sorted(spans, key=lambda x: x.start)


# A volatility window named in a clause: "38.5% over 60 days".
_VOL_WINDOW = re.compile(r"\b(20|60)[- ]?(?:days?|d|sessions?)\b", re.I)

_LIST_SEPARATOR = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+")


def _lists(s: str, spans: Sequence[tuple[int, int, object]]) -> list[list[tuple[int, int, object]]]:
    """The runs of ``spans`` written as a list: "a, b and c"."""
    runs: list[list] = []
    for span in spans:
        if runs and _LIST_SEPARATOR.fullmatch(s[runs[-1][-1][1] : span[0]]):
            runs[-1].append(span)
        else:
            runs.append([span])
    return [r for r in runs if len(r) > 1 and "and" in s[r[-2][1] : r[-1][0]]]


def _count_noun(s: str, pos: int) -> str | None:
    return next((metric for p, metric in _COUNT_NOUNS if p.match(s, pos)), None)


def _respective(s: str, assets: Sequence[_Span], taken: list[tuple[int, int]]) -> dict[int, tuple]:
    """Number position → (holding, count metric), for "MSFT, NVDA and JPM ...
    1, 2 and 3 breaches": a list of figures pairs in order with the nearest
    list of as many holdings before it, and a count noun after the last figure
    is every figure's."""
    holdings = _lists(s, [(a.start, a.end, a.value) for a in assets if a.value is not None])
    numbers = [
        (m.start(), m.end(), None)
        for m in _NUMBER.finditer(s)
        if not _masked(m.start("num"), m.end("num"), taken)
    ]
    out: dict[int, tuple] = {}
    for run in _lists(s, numbers):
        named = [h for h in holdings if len(h) == len(run) and h[-1][1] <= run[0][0]]
        if named:
            noun = _count_noun(s, run[-1][1])
            out.update({n[0]: (h[2], noun) for n, h in zip(run, named[-1])})
    return out


def _clause_bounds(s: str, pos: int) -> tuple[int, int]:
    start, end = 0, len(s)
    for m in _CLAUSE_BREAK.finditer(s):
        if m.end() <= pos:
            start = m.end()
        elif m.start() >= pos:
            end = m.start()
            break
    return start, end


def _nearest_before(spans, pos, lo):
    cands = [x for x in spans if lo <= x.start and x.end <= pos]
    return cands[-1] if cands else None


def _nearest_after(spans, pos, hi):
    cands = [x for x in spans if x.start >= pos and x.end <= hi]
    return cands[0] if cands else None


def _resolve_asset(assets, s_len, pos, clause, section_asset):
    lo, hi = clause
    for found in (
        _nearest_before(assets, pos, lo),
        _nearest_after(assets, pos, hi),
        _nearest_before(assets, pos, 0),
    ):
        if found is not None:
            return found.value
    if section_asset is not None:
        return section_asset
    found = _nearest_after(assets, pos, s_len)
    return found.value if found is not None else None


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Number:
    start: int
    end: int
    candidates: tuple[float, ...]
    raw: float
    integer: bool  # written without a decimal point or unit
    signed: int  # -1 / +1 when written with an explicit sign, else 0
    steps: tuple[float, ...]  # per candidate, one unit of its last written digit
    bare: bool  # no unit: the second candidate reads it as a percentage

    def readings(self, f: Fact) -> list[tuple[float, float]]:
        """The (candidate, step) pairs that may be compared with ``f``: a
        bare number's percentage reading only when ``f`` is a fraction."""
        pairs = list(zip(self.candidates, self.steps))
        return pairs[:1] if self.bare and not f.fraction else pairs


def _parse_number(m: re.Match) -> _Number:
    raw = float(m.group("num").replace(",", ""))
    unit = (m.group("unit") or "").strip().lower()
    if unit in ("%", "pp") or unit.startswith("percentage"):
        divisors = (100,)
    elif unit.startswith("b"):
        divisors = (10_000,)
    elif unit in ("x", "×"):
        divisors = (1,)
    else:
        divisors = (1, 100)
    cands = tuple(raw / d for d in divisors)
    step = 10.0 ** -len(m.group("num").partition(".")[2])
    sign = m.group("sign")
    signed = 0 if not sign else (1 if sign == "+" else -1)
    if signed < 0:
        cands = tuple(-c for c in cands)
        raw = -raw
    integer = not unit and "." not in m.group("num")
    steps = tuple(step / d for d in divisors)
    return _Number(m.start(), m.end(), cands, raw, integer, signed, steps, bare=len(divisors) > 1)


def _within(claim: float, truth: float, signed: int, rel_tol: float, abs_floor: float) -> float | None:
    """Distance if ``claim`` matches ``truth`` within the hybrid tolerance."""
    if signed and truth != 0 and math.copysign(1, claim) != math.copysign(1, truth):
        return None
    diff = abs(abs(claim) - abs(truth))
    return diff if diff <= max(rel_tol * abs(truth), abs_floor) else None


def _best(num: _Number, facts: Sequence[Fact], rel_tol: float, abs_floor: float) -> Fact | None:
    best, best_d = None, math.inf
    for f in facts:
        if f.exact:
            d = 0.0 if num.integer and abs(num.raw) == f.value else None
        else:
            ds = [_within(c, f.value, num.signed, rel_tol, abs_floor) for c, _ in num.readings(f)]
            ds = [d for d in ds if d is not None]
            d = min(ds) if ds else None
        if d is not None and d < best_d:
            best, best_d = f, d
    return best


def _scope(fam: _Family | None, asset: str | None, count_metric: str | None):
    """(asset after family rules, the asset's own metrics, unattributable).
    ``None`` metrics mean any field."""
    if count_metric is not None:
        return asset, (count_metric,), asset is None  # counts are per ticker
    if fam is None:
        return asset, None, False
    if asset is not None and not fam.asset and fam.portfolio:
        asset = None  # a portfolio-only metric is the portfolio's
    if asset is None and not fam.portfolio and fam.asset:
        return None, fam.asset, True  # a per-asset metric with no ticker named
    return asset, (fam.portfolio if asset is None else fam.asset), False


def _same_metric(f: Fact, fam: _Family | None, count_metric: str | None) -> bool:
    """Whether ``f`` is the claim's metric, for whichever asset ``f`` belongs to."""
    if count_metric is not None:
        return f.metric == count_metric
    if fam is None:
        return True
    return f.metric in (fam.asset if f.asset is not None else fam.portfolio)


def _judge_number(num, fam, asset, count_metric, facts, rel_tol, abs_floor):
    """(asset, metric, status, matched_field) for one number."""
    asset, own_m, unattributable = _scope(fam, asset, count_metric)

    def pick(pred):
        return [f for f in facts if pred(f)]

    def metric_ok(f, metrics):
        return metrics is None or f.metric in metrics

    if unattributable:
        hit = _best(num, pick(lambda f: f.asset is not None and metric_ok(f, own_m)), rel_tol, abs_floor)
        if hit:
            return None, hit.metric, "verified", hit.path
        return None, (own_m or (None,))[0], "unverified_number", None

    own = pick(lambda f: f.asset == asset and metric_ok(f, own_m))
    hit = _best(num, own, rel_tol, abs_floor)
    if hit:
        return asset, hit.metric, "verified", hit.path
    others = pick(lambda f: f.asset != asset and _same_metric(f, fam, count_metric))
    hit = _best(num, others, rel_tol, abs_floor)
    if hit:
        if fam is None and asset is None:
            # No metric and no asset named: attribution can't be judged.
            return hit.asset, hit.metric, "verified", hit.path
        return asset, hit.metric, "wrong_asset", hit.path
    metric = count_metric or (own_m[0] if own_m else None)
    return asset, metric, "unverified_number", None


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Ctx:
    facts: list[Fact]
    changes: dict
    tickers: list[str]  # holdings, longest first
    investigations: dict[str, InvestigationResult]
    evidence: dict[str, list[Fact]]
    names: frozenset[str]  # capitalized words that name data: holdings, tool tickers
    rel_tol: float
    abs_floor: float


def _by_ticker(investigations) -> dict[str, InvestigationResult]:
    if not investigations:
        return {}
    if isinstance(investigations, Mapping):
        return dict(investigations)
    return {inv.ticker: inv for inv in investigations}


def verify_commentary(
    text: str | Mapping[str, str],
    snapshot: RiskSnapshot,
    backtest: Mapping[str, BacktestResult] | None = None,
    anomalies: Sequence[AnomalyRecord] = (),
    *,
    investigations: Mapping[str, InvestigationResult] | Sequence[InvestigationResult] | None = None,
    rel_tol: float = REL_TOL,
    abs_floor: float = ABS_FLOOR,
    recent_falls: Mapping[str, tuple[str, float]] | None = None,
) -> GuardrailReport:
    """Checks 1–5 of §10.5 on the final commentary.

    ``text`` is either one string (read as the portfolio summary) or the
    sections: ``{"portfolio_summary": ..., "<TICKER>": ...}``, the keys of
    `CommentaryDraft` / `ReviewVerdict.revised_sections`. A ticker section's
    sentences default to that ticker (§10.5 check 2's carry-over).
    ``investigations`` is ``state["investigations"]`` (a list) or a dict by
    ticker; with none, every explanatory claim fails and relational ones
    stand on the snapshot alone.
    """
    sections = {PORTFOLIO_SECTION: text} if isinstance(text, str) else dict(text)
    facts = ground_truth(snapshot, backtest, anomalies)
    facts += [
        Fact(t, "anomaly.return", value, f"{t}.large_recent_fall[{day}]")
        for t, (day, value) in (recent_falls or {}).items()
    ]
    invs = _by_ticker(investigations)
    ctx = _Ctx(
        facts=facts,
        changes={(f.asset, f.metric[len("change.") :]): f for f in facts if f.metric.startswith("change.")},
        tickers=sorted(snapshot.per_asset, key=len, reverse=True),
        investigations=invs,
        evidence=evidence_facts(invs),
        names=frozenset(snapshot.per_asset) | _evidence_names(invs),
        rel_tol=rel_tol,
        abs_floor=abs_floor,
    )

    claims: list[Claim] = []
    for key, body in sections.items():
        section_asset = key if key in snapshot.per_asset else None
        sentences = _sentences(body or "")
        numeric = [_sentence_claims(s, section_asset, ctx) for s in sentences]
        cited = {  # tickers whose evidence this section cites
            c.matched_field.split(".evidence[")[0]
            for cs in numeric
            for c in cs
            if c.status == "verified" and c.matched_field and ".evidence[" in c.matched_field
        }
        for s, cs in zip(sentences, numeric):
            claims += cs + _causal_claims(s, section_asset, ctx, cited)
    return _report(claims)


def _speaks_for_investigation(s: str, ctx: _Ctx) -> bool:
    """Whether a sentence presents figures as the Investigator's findings."""
    if _EXPLANATORY.search(s) or _EVIDENCE_WORDS.search(s):
        return True
    if any(p.search(s) for _, p in _HYPOTHESIS):
        return True
    tool_names = ctx.names - set(ctx.tickers)
    return any(t in tool_names for t in _TOKEN.findall(s))


def _tool_results(fam, count_metric, facts: Sequence[Fact]) -> list[Fact]:
    """The tool results a number read as this metric may be: none for a
    metric no tool returns."""
    if count_metric is not None:
        keys = _EVIDENCE_COUNTS.get(count_metric, ())
        return [f for f in facts if f.metric[len("evidence.") :] in keys]
    if fam is not None and fam.name not in _EVIDENCE_FAMILIES:
        return []
    return list(facts)


def _rounds_to(num: _Number, f: Fact) -> bool:
    """Whether the figure is ``f`` rounded to the precision it was written with."""
    if f.exact:
        return num.integer and abs(num.raw) == f.value
    return any(
        _within(c, f.value, num.signed, 0.0, step / 2 + 1e-12) is not None
        for c, step in num.readings(f)
    )


def _judge_evidence(num, fam, count_metric, asset, unattributable, ctx: _Ctx):
    """Check 5 for a number the snapshot left unverified (or gave to another
    asset): (asset, status, matched_field) from the tool results, or None."""
    if asset is None or unattributable:
        pool = _tool_results(fam, count_metric, [f for fs in ctx.evidence.values() for f in fs])
        hit = _best(num, pool, ctx.rel_tol, ctx.abs_floor)
        return (hit.asset, "verified", hit.path) if hit else None
    hit = _best(num, _tool_results(fam, count_metric, ctx.evidence.get(asset, ())), ctx.rel_tol, ctx.abs_floor)
    if hit:
        return asset, "verified", hit.path
    others = [f for t, fs in ctx.evidence.items() if t != asset for f in fs]
    others = _tool_results(fam, count_metric, others)
    hit = _best(num, others, ctx.rel_tol, ctx.abs_floor)
    return (asset, "wrong_asset", hit.path) if hit else None


def _sentence_claims(s, section_asset, ctx: _Ctx) -> list[Claim]:
    """Checks 1, 2, 3 and 5: the numbers and direction words of a sentence."""
    facts, rel_tol, abs_floor = ctx.facts, ctx.rel_tol, ctx.abs_floor
    mentions, taken = _metric_mentions(s)
    assets = _asset_mentions(s, ctx.tickers)
    ignored = [(m.start(), m.end()) for m in _IGNORE.finditer(s)]
    asset_spans = [(a.start, a.end) for a in assets]
    for_investigation = bool(ctx.investigations) and _speaks_for_investigation(s, ctx)

    # Checks 1, 2 and 5: numbers.
    numbers = []  # [clause, family name, asset, claim fields]
    respective = _respective(s, assets, taken + ignored + asset_spans)
    label = None  # the last bare "95%" / "99%": (position, "95" or "99")
    for m in _NUMBER.finditer(s):
        if _masked(m.start("num"), m.end("num"), taken + ignored + asset_spans):
            continue
        nxt = s[m.end() : m.end() + 1]
        if not m.group("unit") and nxt.isascii() and nxt.isalpha():
            continue  # 3rd, 60d, Q3...
        num = _parse_number(m)
        if (
            not num.signed
            and num.raw in (95, 99)
            and (m.group("unit") or "").strip() == "%"
            and _VAR_SENTENCE.search(s)
        ):
            label = (num.start, f"{num.raw:.0f}")
            continue  # "... and at 99% at 5.25%": a confidence label in a VaR sentence
        if num.integer and not num.signed and (1900 <= num.raw <= 2100 or num.raw == 252):
            if not any(p.match(s, num.end) for p, _ in _COUNT_NOUNS):
                continue  # a year, or the annualization factor
        clause = _clause_bounds(s, num.start)
        listed, listed_noun = respective.get(num.start, (None, None))
        count_metric = _count_noun(s, num.end) or listed_noun
        fam, found = None, None
        if count_metric is None:
            after = _nearest_after(mentions, num.end, len(s))
            if after is not None and not s[num.end : after.start].strip():
                fam = after.value  # "4.2σ", "25.2 expected"
            else:
                found = _nearest_before(mentions, num.start, clause[0]) or _nearest_after(
                    mentions, num.end, clause[1]
                )
                borrowed = found is None
                if borrowed:
                    found = _nearest_before(mentions, num.start, 0)
                fam = found.value if found else None
                window = _VOL_WINDOW.search(s[clause[0] : clause[1]])
                if borrowed and window and fam and fam.name.startswith("vol"):
                    fam = _BY_NAME[f"vol_{window.group(1)}d"]
                if label and found and fam.name in ("var_95", "var_99") and label[0] > found.start:
                    fam = _BY_NAME[f"var_{label[1]}"]
        if fam is None and count_metric is None and num.bare:  # no metric: only as written
            num = replace(num, candidates=num.candidates[:1], steps=num.steps[:1], bare=False)
        asset = listed or _resolve_asset(assets, len(s), num.start, clause, section_asset)
        bracket = _TICKERS_AFTER.match(s, num.end)
        named = [x.value for x in _asset_mentions(bracket.group(1), ctx.tickers)] if bracket else []
        if any(named):
            asset = next(t for t in named if t)
        a, metric, status, field = _judge_number(num, fam, asset, count_metric, facts, rel_tol, abs_floor)
        note = None
        if status == "verified":
            if for_investigation:  # also one of the asset's tool results: cite that
                results = _tool_results(fam, count_metric, ctx.evidence.get(a, ()))
                hit = _best(num, [f for f in results if _rounds_to(num, f)], rel_tol, abs_floor)
                if hit:
                    metric, field = hit.metric, hit.path
        elif ctx.evidence:
            unattributable = a is None and asset is not None
            ev = _judge_evidence(num, fam, count_metric, a, unattributable, ctx)
            if ev is not None and (ev[1] == "verified" or status == "unverified_number"):
                a, status, field = ev
            elif status == "unverified_number" and for_investigation:
                if a is None or a in ctx.investigations:
                    status = "uncited_evidence"
                    whose = f"{a}'s" if a else "any investigation's"
                    note = f"figure attributed to the investigation is in none of {whose} tool results"
        numbers.append(
            [clause, fam.name if fam else None, a, dict(
                sentence=s, asset=a, metric=metric, parsed_value=num.candidates[0],
                stated_direction=None, matched_field=field, status=status, note=note,
            )]
        )

    # Check 3: direction words.
    standalone = []
    for m in _DIRECTION.finditer(s):
        if _NEGATION.search(" ".join(s[: m.start()].split()[-3:])):
            continue  # "did not rise": no sign to compare against
        clause = _clause_bounds(s, m.start())
        if _EVIDENCE_WORDS.search(s[clause[0] : clause[1]]):
            continue  # "peer correlation rose": a tool result, not the snapshot's change
        # A noun form names its own metric: "a sharp rise in correlation" is
        # about correlation, not the metric earlier in the clause (eval run
        # 20261226T205833Z: "the 0.02% diversification benefit comes alongside
        # a sharp rise in correlation" was read as diversification rising).
        after = _nearest_after(mentions, m.end(), clause[1])
        of_form = _NOUN_DIRECTION.match(s, m.end())
        if after is not None and of_form and m.end() <= after.start <= of_form.end():
            found = after
        else:
            found = _nearest_before(mentions, m.start(), clause[0]) or after
        if found is None:
            continue
        fam: _Family = found.value
        asset = _resolve_asset(assets, len(s), m.start(), clause, section_asset)
        if asset is not None and fam.asset_change is None and fam.portfolio_change is not None:
            asset = None
        key = fam.asset_change if asset is not None else fam.portfolio_change
        truth = ctx.changes.get((asset, key)) if key else None
        if truth is None:
            continue  # no change entry: the direction can't be checked
        stated = "up" if m.group(1).lower() in DIRECTION_UP else "down"
        ok = truth.value > 0 if stated == "up" else truth.value < 0
        status = "verified" if ok else "wrong_direction"

        for n in numbers:
            n_clause, n_fam, n_asset, c = n
            if (n_clause, n_fam, n_asset) == (clause, fam.name, asset) and c["stated_direction"] is None:
                c["stated_direction"] = stated
                if c["status"] == "verified" and status != "verified":
                    c["status"] = status
                    c["matched_field"] = truth.path
                break
        else:
            standalone.append(
                Claim(
                    sentence=s,
                    asset=asset,
                    metric=key,
                    parsed_value=None,
                    stated_direction=stated,
                    matched_field=truth.path,
                    status=status,
                )
            )
    return [Claim(**n[3]) for n in numbers] + standalone


# --------------------------------------------------------------------------
# Check 4: causal claims
# --------------------------------------------------------------------------


def _outside_terms(s: str, names: frozenset[str]) -> list[str]:
    """What the sentence names that no data source in the system knows."""
    found = [m.group(0) for m in _EVENT.finditer(s)] + _EVENT_CASED.findall(s)
    for m in _TOKEN.finditer(s):
        tok = re.sub(r"['’]s$", "", m.group(0))
        if not any(ch.isupper() for ch in tok):
            continue
        before = s[: m.start()].rstrip()
        if not before or before[-1] in _PHRASE_START:
            continue  # first word of the sentence or a phrase
        if tok in names or tok.lower() in _OWN_TERMS:
            continue
        # A holding pair such as "JPM-XOM" is DATA's own pairwise_correlation
        # key, not an outside name (eval run 20261226T205833Z: three false
        # rejects, each costing correction rounds).
        parts = re.split(r"[-/–]", tok)
        if len(parts) > 1 and all(p in names for p in parts):
            continue
        found.append(tok)
    out, seen = [], set()
    for t in found:
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def _hypotheses(s: str) -> tuple[list[tuple[int, str]], set[str], set[str]]:
    """(term positions, hypotheses stated, hypotheses denied)."""
    positions, stated, denied = [], set(), set()
    for name, pat in _HYPOTHESIS:
        for m in pat.finditer(s):
            positions.append((m.start(), name))
            lo, _ = _clause_bounds(s, m.start())
            if _DENIAL.search(s[lo : m.start()]) or _DENIED_BEFORE.search(s[: m.start()]):
                denied.add(name)
            else:
                stated.add(name)
    return sorted(positions), stated, denied


def stated_hypotheses(text: str) -> set[str]:
    """The Investigator hypotheses ``text`` states (denied ones left out), as
    check 4 reads them: ``{"market_wide"}`` for "The move was market-wide,
    not idiosyncratic." The Commentary Writer uses it to check that each
    investigated ticker's section states its finding."""
    return {h for s in _sentences(text or "") for h in _hypotheses(s)[1]}


def _subjects(s: str, pos: int, section_asset, ctx: _Ctx) -> list[str | None]:
    """The assets a causal sentence is about: holdings (or "portfolio") named
    before ``pos``, else the section's ticker, else any named, else the
    portfolio."""
    spans = _asset_mentions(s, ctx.tickers)
    for pick in ([x.value for x in spans if x.end <= pos], None, [x.value for x in spans]):
        if pick is None:
            if section_asset is not None:
                return [section_asset]
            continue
        if pick:
            return list(dict.fromkeys(pick))
    return [None]


def _causal(s, asset, status, note, field=None) -> Claim:
    return Claim(
        sentence=s,
        asset=asset,
        metric=None,
        parsed_value=None,
        stated_direction=None,
        matched_field=field,
        status=status,
        note=note,
    )


def _causal_claims(s: str, section_asset, ctx: _Ctx, cited: set[str]) -> list[Claim]:
    """Check 4 for one sentence: at most one claim per asset it is about."""
    outside = _outside_terms(s, ctx.names)
    if outside:
        asset = _subjects(s, len(s), section_asset, ctx)[0]
        return [
            _causal(
                s, asset, "unsupported_causal",
                f"outside event: names {', '.join(outside)}, which no data source in the system "
                "supports; describe the move with the data instead",
            )
        ]  # fmt: skip

    marker = _EXPLANATORY.search(s)
    positions, stated, denied = _hypotheses(s)
    if marker or positions:
        pos = marker.start() if marker else positions[0][0]
        return [
            _explanatory(s, a, marker, stated, denied, ctx, cited)
            for a in _subjects(s, pos, section_asset, ctx)
        ]

    parts = _relational_parts(s)
    if parts is None:
        return []
    subjects = _subjects(s, len(s), section_asset, ctx)
    evidence_ok = any(a in ctx.investigations for a in subjects)
    bare = [p for p in parts if not _names_data(p, ctx, evidence_ok)]
    if bare:
        return [
            _causal(
                s, subjects[0], "unsupported_causal",
                f"relational claim: \"{bare[0]}\" names no figure or metric in the data",
            )
        ]  # fmt: skip
    return [_causal(s, subjects[0], "verified", "relational claim: every side names data")]


def _explanatory(s, asset, marker, stated, denied, ctx: _Ctx, cited) -> Claim:
    """Category B: an explanation needs the asset's investigation to back it."""
    who = asset or "the portfolio"
    inv = ctx.investigations.get(asset) if asset is not None else None
    if inv is None:
        return _causal(
            s, asset, "unsupported_causal",
            f"explanatory claim about {who}, which has no investigation; use relational language",
        )  # fmt: skip
    found = inv.hypothesis
    if found == "inconclusive":
        if marker is None and not stated:
            return _causal(s, asset, "verified", f"{who}'s investigation was inconclusive; no cause stated")
        return _causal(
            s, asset, "unsupported_causal",
            f"{who}'s investigation was inconclusive, so it supports no cause",
        )  # fmt: skip
    if found in denied or stated - {found}:
        said = ", ".join(sorted(stated - {found})) or f"not {found}"
        return _causal(
            s, asset, "unsupported_causal",
            f"says {said}; {who}'s investigation found {found}",
        )  # fmt: skip
    if found not in stated:
        return _causal(
            s, asset, "unsupported_causal",
            f"explains without stating the hypothesis; {who}'s investigation found {found}",
        )  # fmt: skip
    if asset not in cited:
        return _causal(
            s, asset, "unsupported_causal",
            f"cites no figure from {who}'s evidence chain",
        )  # fmt: skip
    return _causal(
        s, asset, "verified",
        f"{found}, as {who}'s investigation found, citing its evidence",
        f"{asset}.investigation.hypothesis",
    )  # fmt: skip


def _relational_parts(s: str) -> list[str] | None:
    """The sides a relational sentence relates, or None without a marker."""
    skip = [(m.start(), m.end()) for m in _NOT_RELATIONAL.finditer(s)]
    marks = [m for m in _RELATIONAL.finditer(s) if not _masked(m.start(), m.end(), skip)]
    if not marks:
        return None
    cuts = [0] + [x for m in marks for x in (m.start(), m.end())] + [len(s)]
    parts = [s[cuts[k] : cuts[k + 1]] for k in range(0, len(cuts), 2)]
    if not parts[0].strip(" ,"):
        # "As correlations rose, the benefit fell": the leading phrase ends at its comma.
        head, sep, tail = parts[1].partition(",")
        parts = ([head, tail] if sep else [head]) + parts[2:]
    out = [p.strip(" ,.;:!?") for p in parts]
    return [p for p in out if p]


def _names_data(part: str, ctx: _Ctx, evidence_ok: bool) -> bool:
    if any(f.pattern.search(part) for f in _DATA_FAMILIES) or _DATA_WORDS.search(part):
        return True
    if any(x.value is not None for x in _asset_mentions(part, ctx.tickers)):
        return True
    if evidence_ok and _EVIDENCE_WORDS.search(part):
        return True
    ignored = [(m.start(), m.end()) for m in _IGNORE.finditer(part)]
    for m in _NUMBER.finditer(part):
        if not _masked(m.start("num"), m.end("num"), ignored):
            n = _parse_number(m)
            if not (n.integer and 1900 <= n.raw <= 2100):
                return True
    return False


def _report(claims: list[Claim]) -> GuardrailReport:
    def count(status):
        return sum(c.status == status for c in claims)

    failures = {
        s: count(s)
        for s in (
            "unverified_number",
            "wrong_asset",
            "wrong_direction",
            "unsupported_causal",
            "uncited_evidence",
        )
    }
    return GuardrailReport(
        claims=claims,
        n_verified=count("verified"),
        n_unverified_number=failures["unverified_number"],
        n_wrong_asset=failures["wrong_asset"],
        n_wrong_direction=failures["wrong_direction"],
        n_unsupported_causal=failures["unsupported_causal"],
        n_uncited_evidence=failures["uncited_evidence"],
        passed=not any(failures.values()),
    )
