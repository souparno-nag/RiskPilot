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
→ 0.0045, ``1.6x`` → 1.6, and a bare ``0.62`` or ``2.1`` tries both
scales (as written and ÷100). Magnitudes are compared, because the sign is
usually in the words ("fell 2.3%", "a 2.1% loss"); an explicit ``-``/``+``
must also agree with the truth's sign. Not claims at all (the ignore-list):

- labels: the confidence in "95% VaR", "VaR at 99%", "95% confidence".
  A plain "VaR" in a sentence labelled "99% confidence"/"99% level" is
  the 99% VaR;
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
an earlier clause is a weaker reading, so any field of the same asset may
also match ("volatility is 42.1%, versus 38.5% over 60 days"). No metric
word at all means any field of the asset may match.

**Which asset** (check 2): the nearest ticker or "portfolio" before the
number in its clause, then after it in the clause, then before it in the
sentence, then the section's own ticker (``per_asset`` carry-over), then
after it in the sentence; with none, the portfolio. A metric that exists
only at portfolio level (diversification benefit) is the portfolio's
whatever the asset; one that exists only per asset (kurtosis), mentioned
with no ticker, is unattributable (``asset=None``) and may match any asset.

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

Checks 4–5 (causal claims and evidence citations) are T6.2; their counts
are zero here.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from riskpilot.models import AnomalyRecord, BacktestResult, Claim, GuardrailReport, RiskSnapshot

__all__ = ["ABS_FLOOR", "REL_TOL", "Fact", "ground_truth", "verify_commentary"]

REL_TOL = 0.01  # thresholds.yaml guardrail_rel_tol; the node passes the config value
ABS_FLOOR = 0.0005  # 0.05 percentage points (§10.5)
PORTFOLIO_SECTION = "portfolio_summary"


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

    for r in anomalies:
        kind = "return" if r.metric in ("return", "multivariate") else r.metric
        where = f"{r.ticker}.anomalies[{r.observed_on.isoformat()}/{r.method}/{r.metric}]"
        add(r.ticker, f"anomaly.{kind}", r.value, f"{where}.value")
        add(r.ticker, "anomaly.score", r.score, f"{where}.score")
    return facts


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
    _fam("breach_rate", r"\b(?:breach|exceedance)[_ ]rate\b", ("breach_rate",)),
    _fam("expected", r"\bexpected(?:[_ ]breaches|\s+exceedances)?\b", ("expected_breaches",)),
    _fam(
        "breaches",
        r"\bbreach(?:es|ed)?\b|\bexceedances?\b|\bn_breaches\b",
        ("n_breaches", "expected_breaches", "breach_rate"),
    ),
    _fam("test_days", r"\btest(?:ing)?[- ]days?\b|\bn_days\b|\btest\s+period\b", ("n_days",)),
    _fam("observations", r"\bobservations?\b|\bn_observations\b", ("n_observations",)),
    _fam("kupiec", r"\bkupiec\b", ("p_value_uc", "lr_uc")),
    _fam("christoffersen", r"\bchristoffersen\b|\bindependence\s+test\b", ("p_value_ind", "lr_ind")),
    _fam("p_value", r"\bp[- ]?values?\b|\bp(?=\s*[=<>])", ("p_value_uc", "p_value_ind")),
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
        r"|\b(?:anomaly|isolation[- ]forest|iforest)\s+scores?\b",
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
    r"(?!\s+tested)",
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

_CLAUSE_BREAK = re.compile(
    r",(?!\d)|;|:|—|–|\s-\s|\(|\)"
    r"|\b(?:and|but|while|whereas|as|although|though|with|versus|vs\.?|than|compared\s+(?:with|to))\b",
    re.I,
)
_ABBREVIATIONS = ("vs.", "e.g.", "i.e.", "approx.", "etc.", "cf.")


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


def _parse_number(m: re.Match) -> _Number:
    raw = float(m.group("num").replace(",", ""))
    unit = (m.group("unit") or "").strip().lower()
    if unit in ("%", "pp") or unit.startswith("percentage"):
        cands = (raw / 100,)
    elif unit.startswith("b"):
        cands = (raw / 10_000,)
    elif unit in ("x", "×"):
        cands = (raw,)
    else:
        cands = (raw, raw / 100)
    sign = m.group("sign")
    signed = 0 if not sign else (1 if sign == "+" else -1)
    if signed < 0:
        cands = tuple(-c for c in cands)
        raw = -raw
    integer = not unit and "." not in m.group("num")
    return _Number(m.start(), m.end(), cands, raw, integer, signed)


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
            ds = [_within(c, f.value, num.signed, rel_tol, abs_floor) for c in num.candidates]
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


def _judge_number(num, fam, asset, count_metric, facts, rel_tol, abs_floor, inherited=False):
    """(asset, metric, status, matched_field) for one number.

    ``inherited``: the metric came from an earlier clause, not the number's
    own, so any field of the same asset may also match before misattribution
    is considered ("volatility is 42.1%, versus 38.5% over 60 days").
    """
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
    if inherited:
        hit = _best(num, pick(lambda f: f.asset == asset), rel_tol, abs_floor)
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


def verify_commentary(
    text: str | Mapping[str, str],
    snapshot: RiskSnapshot,
    backtest: Mapping[str, BacktestResult] | None = None,
    anomalies: Sequence[AnomalyRecord] = (),
    *,
    rel_tol: float = REL_TOL,
    abs_floor: float = ABS_FLOOR,
) -> GuardrailReport:
    """Checks 1–3 of §10.5 on the final commentary.

    ``text`` is either one string (read as the portfolio summary) or the
    sections: ``{"portfolio_summary": ..., "<TICKER>": ...}``, the keys of
    `CommentaryDraft` / `ReviewVerdict.revised_sections`. A ticker section's
    sentences default to that ticker (§10.5 check 2's carry-over).
    """
    sections = {PORTFOLIO_SECTION: text} if isinstance(text, str) else dict(text)
    facts = ground_truth(snapshot, backtest, anomalies)
    tickers = sorted(snapshot.per_asset, key=len, reverse=True)
    changes = {(f.asset, f.metric[len("change.") :]): f for f in facts if f.metric.startswith("change.")}

    claims: list[Claim] = []
    for key, body in sections.items():
        section_asset = key if key in snapshot.per_asset else None
        for sentence in _sentences(body or ""):
            claims += _sentence_claims(
                sentence, section_asset, tickers, facts, changes, rel_tol, abs_floor
            )
    return _report(claims)


def _sentence_claims(s, section_asset, tickers, facts, changes, rel_tol, abs_floor) -> list[Claim]:
    mentions, taken = _metric_mentions(s)
    assets = _asset_mentions(s, tickers)
    ignored = [(m.start(), m.end()) for m in _IGNORE.finditer(s)]
    asset_spans = [(a.start, a.end) for a in assets]

    # Check 1 + 2: numbers.
    numbers = []  # [clause, family name, asset, claim fields]
    for m in _NUMBER.finditer(s):
        if _masked(m.start("num"), m.end("num"), taken + ignored + asset_spans):
            continue
        nxt = s[m.end() : m.end() + 1]
        if not m.group("unit") and nxt.isascii() and nxt.isalpha():
            continue  # 3rd, 60d, Q3...
        num = _parse_number(m)
        if num.integer and not num.signed and (1900 <= num.raw <= 2100 or num.raw == 252):
            if not any(p.match(s, num.end) for p, _ in _COUNT_NOUNS):
                continue  # a year, or the annualization factor
        clause = _clause_bounds(s, num.start)
        count_metric = next((metric for p, metric in _COUNT_NOUNS if p.match(s, num.end)), None)
        fam, inherited = None, False
        if count_metric is None:
            after = _nearest_after(mentions, num.end, len(s))
            if after is not None and not s[num.end : after.start].strip():
                fam = after.value  # "4.2σ", "25.2 expected"
            else:
                found = _nearest_before(mentions, num.start, clause[0]) or _nearest_after(
                    mentions, num.end, clause[1]
                )
                if found is None:
                    found = _nearest_before(mentions, num.start, 0)
                    inherited = found is not None
                fam = found.value if found else None
        asset = _resolve_asset(assets, len(s), num.start, clause, section_asset)
        a, metric, status, field = _judge_number(
            num, fam, asset, count_metric, facts, rel_tol, abs_floor, inherited
        )
        numbers.append(
            [clause, fam.name if fam else None, a, dict(
                sentence=s, asset=a, metric=metric, parsed_value=num.candidates[0],
                stated_direction=None, matched_field=field, status=status,
            )]
        )

    # Check 3: direction words.
    standalone = []
    for m in _DIRECTION.finditer(s):
        if _NEGATION.search(" ".join(s[: m.start()].split()[-3:])):
            continue  # "did not rise": no sign to compare against
        clause = _clause_bounds(s, m.start())
        found = _nearest_before(mentions, m.start(), clause[0]) or _nearest_after(
            mentions, m.end(), clause[1]
        )
        if found is None:
            continue
        fam: _Family = found.value
        asset = _resolve_asset(assets, len(s), m.start(), clause, section_asset)
        if asset is not None and fam.asset_change is None and fam.portfolio_change is not None:
            asset = None
        key = fam.asset_change if asset is not None else fam.portfolio_change
        truth = changes.get((asset, key)) if key else None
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
