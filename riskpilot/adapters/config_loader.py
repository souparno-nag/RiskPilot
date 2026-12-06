"""Load and validate `config/portfolio.yaml` + `config/thresholds.yaml` (Design §16).

Validation fails loudly and never degrades silently:

1. portfolio weights sum to 1.0 ± 0.001 (never renormalized);
2. every portfolio ticker has a ``peer_map`` key (``[]`` is a valid,
   explicit "no natural peers"; a missing key is an error);
3. the benchmark ticker resolves to fetchable data;
4. the benchmark is not a portfolio holding.

Tier resolution is *not* a validation failure: a peer or sector ETF that is
also a holding stays portfolio-tier and is dropped from the context tier.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
DEFAULT_PORTFOLIO_PATH = CONFIG_DIR / "portfolio.yaml"
DEFAULT_THRESHOLDS_PATH = CONFIG_DIR / "thresholds.yaml"

WEIGHT_SUM_TOLERANCE = 0.001

BenchmarkProbe = Callable[[str], bool]
"""Returns True if the ticker resolves to fetchable price data."""


class ConfigError(ValueError):
    """Raised when a config fails to parse or fails a load-time validation."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        bullet_list = "\n".join(f"  - {e}" for e in self.errors)
        super().__init__(f"Invalid RiskPilot config:\n{bullet_list}")


# --------------------------------------------------------------------------
# Typed config
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PortfolioConfig:
    tickers: tuple[str, ...]
    weights: dict[str, float]
    lookback_days: int
    as_of: dt.date | None  # None = today (live run)


@dataclass(frozen=True)
class EscalationConfig:
    recency_window_days: int
    iforest_escalation_percentile: float
    breach_excess_multiple: float
    max_investigations: int


@dataclass(frozen=True)
class InvestigatorConfig:
    max_iterations: int
    recursion_limit: int
    repeat_call_limit: int
    timeout_seconds: int
    whole_run_budget_seconds: int
    benchmark_ticker: str
    sector_etfs: tuple[str, ...]
    peer_map: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class CacheConfig:
    max_age_hours: int
    max_data_lag_business_days: int


@dataclass(frozen=True)
class LLMConfig:
    model: str | None  # pipeline fallback; the provider's *_MODEL in .env wins (adapters/llm.py)
    temperature: float
    max_retries: int


@dataclass(frozen=True)
class ThresholdsConfig:
    var_confidence: tuple[float, ...]
    vol_windows: tuple[int, ...]
    backtest_window: int
    zscore_window: int
    zscore_threshold: float
    fat_tail_kurtosis: float
    iforest_contamination: float
    iforest_random_state: int
    kupiec_alpha: float
    christoffersen_alpha: float
    min_breaches_for_conclusive: int
    low_power_breach_threshold: int
    min_observations: int
    top_anomalies_per_asset: int
    direction_lag_days: int
    guardrail_rel_tol: float
    max_corrections: int  # self-correction retries (§10.5, T6.4)
    escalation: EscalationConfig
    investigator: InvestigatorConfig
    cache: CacheConfig
    llm: LLMConfig


@dataclass(frozen=True)
class RiskPilotConfig:
    portfolio: PortfolioConfig
    thresholds: ThresholdsConfig
    portfolio_tickers: tuple[str, ...]  # holdings
    context_tickers: tuple[str, ...]  # benchmark + sector ETFs + peers, minus holdings

    @property
    def universe(self) -> tuple[str, ...]:
        return self.portfolio_tickers + self.context_tickers


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def yfinance_benchmark_probe(ticker: str) -> bool:
    """Default probe for validation 3: does yfinance return any recent prices?"""
    try:
        import yfinance as yf

        return not yf.Ticker(ticker).history(period="5d").empty
    except Exception:
        return False


def load_config(
    portfolio_path: str | Path = DEFAULT_PORTFOLIO_PATH,
    thresholds_path: str | Path = DEFAULT_THRESHOLDS_PATH,
    *,
    benchmark_probe: BenchmarkProbe = yfinance_benchmark_probe,
) -> RiskPilotConfig:
    """Read both YAML files and return a validated config."""
    return build_config(
        _read_yaml(Path(portfolio_path)),
        _read_yaml(Path(thresholds_path)),
        benchmark_probe=benchmark_probe,
    )


def build_config(
    portfolio: Mapping[str, Any],
    thresholds: Mapping[str, Any],
    *,
    benchmark_probe: BenchmarkProbe = yfinance_benchmark_probe,
) -> RiskPilotConfig:
    """Validate raw config mappings and resolve the two-tier universe.

    Eval cases call this with a per-case portfolio merged against the shipped
    thresholds, so they pass exactly the same validation as a live run.
    """
    port = _parse_portfolio(portfolio)
    thr = _parse_thresholds(thresholds)
    inv = thr.investigator

    errors: list[str] = []

    # 1. Weights sum to 1.0 ± tolerance. Never renormalize.
    total = sum(port.weights.values())
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        errors.append(
            f"portfolio weights sum to {total:.4f}, expected 1.0 ± "
            f"{WEIGHT_SUM_TOLERANCE} (weights are never renormalized)"
        )

    # 2. Every holding has a peer_map key.
    missing_peers = [t for t in port.tickers if t not in inv.peer_map]
    if missing_peers:
        errors.append(
            f"investigator.peer_map has no entry for holding(s) "
            f"{', '.join(missing_peers)}; add one per holding "
            f"(an empty list [] means 'no natural peers')"
        )

    # 3a. Benchmark is a usable symbol (the fetch check runs below).
    benchmark = inv.benchmark_ticker
    if not isinstance(benchmark, str) or not benchmark.strip():
        errors.append("investigator.benchmark_ticker is empty")

    # 4. Benchmark is not a holding.
    elif benchmark in port.tickers:
        errors.append(
            f"benchmark {benchmark} is also a portfolio holding; "
            f"compare_to_benchmark would compare it against itself"
        )

    if errors:
        raise ConfigError(errors)

    # 3b. Benchmark resolves to fetchable data. Runs only once the config is
    # structurally valid, so an obviously broken file never hits the network.
    if not benchmark_probe(benchmark):
        raise ConfigError(
            [f"benchmark ticker {benchmark} did not resolve to fetchable price data"]
        )

    return RiskPilotConfig(
        portfolio=port,
        thresholds=thr,
        portfolio_tickers=port.tickers,
        context_tickers=_resolve_context_tier(port.tickers, inv),
    )


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------


def _read_yaml(path: Path) -> Mapping[str, Any]:
    try:
        data = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        raise ConfigError([f"config file not found: {path}"]) from None
    except yaml.YAMLError as e:
        raise ConfigError([f"{path} is not valid YAML: {e}"]) from None
    if not isinstance(data, Mapping):
        raise ConfigError([f"{path} must be a YAML mapping at the top level"])
    return data


def _check_keys(cls: type, data: Any, section: str) -> dict[str, Any]:
    """Require exactly the dataclass's fields: no missing keys, no unknown ones."""
    if not isinstance(data, Mapping):
        raise ConfigError([f"{section} must be a mapping"])
    expected = {f.name for f in dataclasses.fields(cls)}
    missing = sorted(expected - data.keys())
    unknown = sorted(data.keys() - expected)
    errors = []
    if missing:
        errors.append(f"{section}: missing key(s) {', '.join(missing)}")
    if unknown:
        errors.append(f"{section}: unknown key(s) {', '.join(map(str, unknown))}")
    if errors:
        raise ConfigError(errors)
    return dict(data)


def _parse_portfolio(raw: Mapping[str, Any]) -> PortfolioConfig:
    if not isinstance(raw, Mapping):
        raise ConfigError(["portfolio must be a mapping"])
    # `tickers` is optional: eval cases give only `weights`, whose keys are the
    # tickers. If both are given they must agree.
    data = _check_keys(PortfolioConfig, {"tickers": None, **raw}, "portfolio")
    tickers_given = data["tickers"]

    weights_raw = data["weights"]
    if not isinstance(weights_raw, Mapping) or not weights_raw:
        raise ConfigError(["portfolio.weights must be a non-empty ticker → weight mapping"])
    try:
        weights = {str(t): float(w) for t, w in weights_raw.items()}
    except (TypeError, ValueError):
        raise ConfigError(["portfolio.weights values must be numbers"]) from None

    if tickers_given is None:
        tickers = tuple(weights)
    else:
        tickers = tuple(str(t) for t in tickers_given)
        if len(set(tickers)) != len(tickers):
            raise ConfigError(["portfolio.tickers contains duplicates"])
        if set(tickers) != set(weights):
            raise ConfigError(
                [
                    f"portfolio.tickers {sorted(tickers)} and portfolio.weights "
                    f"keys {sorted(weights)} must name the same holdings"
                ]
            )

    return PortfolioConfig(
        tickers=tickers,
        weights=weights,
        lookback_days=int(data["lookback_days"]),
        as_of=_parse_as_of(data["as_of"]),
    )


def _parse_as_of(value: Any) -> dt.date | None:
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError:
        raise ConfigError(
            [f"portfolio.as_of must be null or a YYYY-MM-DD date, got {value!r}"]
        ) from None


def _parse_thresholds(raw: Mapping[str, Any]) -> ThresholdsConfig:
    data = _check_keys(ThresholdsConfig, raw, "thresholds")

    inv = _check_keys(InvestigatorConfig, data["investigator"], "thresholds.investigator")
    peer_map_raw = inv["peer_map"]
    if not isinstance(peer_map_raw, Mapping):
        raise ConfigError(["thresholds.investigator.peer_map must be a mapping"])
    bad = [t for t, peers in peer_map_raw.items() if not isinstance(peers, list)]
    if bad:
        raise ConfigError(
            [
                f"thresholds.investigator.peer_map entries must be lists "
                f"(use [] for 'no natural peers'): {', '.join(map(str, bad))}"
            ]
        )
    inv["peer_map"] = {
        str(t): tuple(str(p) for p in peers) for t, peers in peer_map_raw.items()
    }
    inv["sector_etfs"] = tuple(str(s) for s in inv["sector_etfs"] or ())

    data["var_confidence"] = tuple(data["var_confidence"])
    data["vol_windows"] = tuple(data["vol_windows"])
    data["escalation"] = EscalationConfig(
        **_check_keys(EscalationConfig, data["escalation"], "thresholds.escalation")
    )
    data["investigator"] = InvestigatorConfig(**inv)
    data["cache"] = CacheConfig(**_check_keys(CacheConfig, data["cache"], "thresholds.cache"))
    data["llm"] = LLMConfig(**_check_keys(LLMConfig, data["llm"], "thresholds.llm"))
    return ThresholdsConfig(**data)


def _resolve_context_tier(
    holdings: tuple[str, ...], inv: InvestigatorConfig
) -> tuple[str, ...]:
    """({benchmark} ∪ sector_etfs ∪ ⋃ peer_map.values()) minus holdings, ordered, deduplicated."""
    candidates = [inv.benchmark_ticker, *inv.sector_etfs]
    for peers in inv.peer_map.values():
        candidates.extend(peers)
    held = set(holdings)
    return tuple(t for t in dict.fromkeys(candidates) if t not in held)
