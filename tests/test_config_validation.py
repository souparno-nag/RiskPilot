"""Load-time config validation (Design §16, tasks T0.2).

The benchmark probe is always faked: these tests never touch the network.
"""

import copy

import pytest
import yaml

from riskpilot.adapters.config_loader import (
    DEFAULT_PORTFOLIO_PATH,
    DEFAULT_THRESHOLDS_PATH,
    ConfigError,
    build_config,
    load_config,
)


def always_fetchable(ticker: str) -> bool:
    return True


@pytest.fixture
def portfolio() -> dict:
    return yaml.safe_load(DEFAULT_PORTFOLIO_PATH.read_text())


@pytest.fixture
def thresholds() -> dict:
    return yaml.safe_load(DEFAULT_THRESHOLDS_PATH.read_text())


def build(portfolio, thresholds, probe=always_fetchable):
    return build_config(portfolio, thresholds, benchmark_probe=probe)


# --- Validation 1: weights sum to 1.0 ± 0.001 ------------------------------


def test_weights_must_sum_to_one(portfolio, thresholds):
    portfolio["weights"]["AAPL"] = 0.15  # total 0.90
    with pytest.raises(ConfigError, match=r"weights sum to 0\.9000"):
        build(portfolio, thresholds)


def test_weights_within_tolerance_accepted(portfolio, thresholds):
    portfolio["weights"]["AAPL"] = 0.2505  # total 1.0005
    cfg = build(portfolio, thresholds)
    assert cfg.portfolio.weights["AAPL"] == 0.2505  # not renormalized


# --- Validation 2: every holding has a peer_map key ------------------------


def test_peer_map_completeness_validated(portfolio, thresholds):
    del thresholds["investigator"]["peer_map"]["MSFT"]
    with pytest.raises(ConfigError, match=r"peer_map has no entry for holding\(s\) MSFT"):
        build(portfolio, thresholds)


def test_empty_peer_list_is_valid(portfolio, thresholds):
    thresholds["investigator"]["peer_map"]["XOM"] = []
    cfg = build(portfolio, thresholds)
    assert cfg.thresholds.investigator.peer_map["XOM"] == ()


# --- Validation 3: benchmark resolves --------------------------------------


def test_benchmark_must_resolve(portfolio, thresholds):
    probed = []

    def unfetchable(ticker):
        probed.append(ticker)
        return False

    with pytest.raises(ConfigError, match=r"benchmark ticker SPY did not resolve"):
        build(portfolio, thresholds, probe=unfetchable)
    assert probed == ["SPY"]


def test_empty_benchmark_fails(portfolio, thresholds):
    thresholds["investigator"]["benchmark_ticker"] = "  "
    with pytest.raises(ConfigError, match=r"benchmark_ticker is empty"):
        build(portfolio, thresholds)


# --- Validation 4: benchmark is not a holding ------------------------------


def test_benchmark_as_holding_fails(portfolio, thresholds):
    portfolio["tickers"].append("SPY")
    portfolio["weights"] = {"AAPL": 0.25, "MSFT": 0.25, "NVDA": 0.20, "JPM": 0.10,
                            "XOM": 0.10, "SPY": 0.10}
    thresholds["investigator"]["peer_map"]["SPY"] = []  # isolate validation 4
    with pytest.raises(ConfigError, match=r"benchmark SPY is also a portfolio holding"):
        build(portfolio, thresholds)


# --- Tier resolution (not a validation failure) ----------------------------


def test_peer_that_is_holding_stays_portfolio_tier(portfolio, thresholds):
    cfg = build(portfolio, thresholds)  # the shipped example config loads cleanly

    assert {"AAPL", "MSFT"} <= set(cfg.portfolio_tickers)
    assert "AAPL" not in cfg.context_tickers
    assert "MSFT" not in cfg.context_tickers
    assert set(cfg.portfolio_tickers).isdisjoint(cfg.context_tickers)
    assert len(cfg.universe) == len(set(cfg.universe))  # no duplicates (GOOGL is listed twice)
    assert {"SPY", "XLK", "XLF", "XLE", "GOOGL", "ORCL", "CVX"} <= set(cfg.context_tickers)


# --- Done-when: a deliberately broken config fails with a clear message ----


def test_broken_config_reports_every_error(portfolio, thresholds):
    portfolio["weights"]["AAPL"] = 0.15  # total 0.90
    del thresholds["investigator"]["peer_map"]["MSFT"]
    probed = []

    with pytest.raises(ConfigError) as exc:
        build(portfolio, thresholds, probe=lambda t: probed.append(t) or True)

    message = str(exc.value)
    assert "weights sum to 0.9000" in message
    assert "peer_map has no entry for holding(s) MSFT" in message
    assert len(exc.value.errors) == 2
    assert probed == []  # a structurally broken config never hits the network


# --- Parsing ---------------------------------------------------------------


def test_load_config_reads_shipped_files():
    cfg = load_config(benchmark_probe=always_fetchable)
    assert cfg.portfolio_tickers == ("AAPL", "MSFT", "NVDA", "JPM", "XOM")
    assert cfg.portfolio.as_of is None
    assert cfg.thresholds.investigator.benchmark_ticker == "SPY"
    assert cfg.thresholds.cache.max_data_lag_business_days == 3


def test_tickers_optional_and_as_of_parsed(portfolio, thresholds):
    # Eval-case shape: weights only (tickers are its keys) plus an as_of date.
    case = {k: v for k, v in portfolio.items() if k != "tickers"}
    case["weights"] = {"AAPL": 0.5, "JPM": 0.5}
    case["as_of"] = "2019-06-11"
    cfg = build(case, thresholds)
    assert cfg.portfolio_tickers == ("AAPL", "JPM")
    assert str(cfg.portfolio.as_of) == "2019-06-11"
    assert "MSFT" in cfg.context_tickers  # no longer held, so context-tier


def test_tickers_must_match_weights(portfolio, thresholds):
    portfolio["tickers"] = ["AAPL", "MSFT", "NVDA", "JPM"]
    with pytest.raises(ConfigError, match=r"must name the same holdings"):
        build(portfolio, thresholds)


def test_unknown_key_fails(portfolio, thresholds):
    thresholds["investigator"]["peer_maps"] = copy.deepcopy(
        thresholds["investigator"]["peer_map"]
    )
    with pytest.raises(ConfigError, match=r"unknown key\(s\) peer_maps"):
        build(portfolio, thresholds)
