"""T1.1: the §8 data models import cleanly, are frozen, and expose `universe`."""

import dataclasses
import datetime as dt

import pandas as pd
import pytest

import riskpilot.models as models
from riskpilot.models import *  # noqa: F403 — the T1.1 done-condition

EXPECTED = {
    "MarketPanel",
    "AssetRisk",
    "PortfolioRisk",
    "RiskSnapshot",
    "BacktestResult",
    "AnomalyRecord",
    "Escalation",
    "ToolCall",
    "InvestigationResult",
    "CommentaryDraft",
    "ReviewVerdict",
    "Claim",
    "GuardrailReport",
}


def test_star_import_exports_every_section8_dataclass():
    assert set(models.__all__) == EXPECTED
    for name in EXPECTED:
        cls = getattr(models, name)
        assert dataclasses.is_dataclass(cls)
        assert cls.__dataclass_params__.frozen, f"{name} is not frozen"


def _panel() -> MarketPanel:  # noqa: F405
    idx = pd.to_datetime(["2020-03-19", "2020-03-20"])
    return MarketPanel(  # noqa: F405
        adj_close=pd.DataFrame({"AAPL": [1.0, 2.0], "SPY": [3.0, 4.0]}, index=idx),
        volume=pd.DataFrame({"AAPL": [10.0, 20.0], "SPY": [30.0, 40.0]}, index=idx),
        portfolio_tickers=["AAPL"],
        context_tickers=["SPY"],
        as_of=dt.date(2020, 3, 20),
        fetched_at=dt.datetime(2020, 3, 21, 9, 0),
        last_data_date=dt.date(2020, 3, 20),
        unavailable={},
    )


def test_market_panel_universe_is_portfolio_then_context():
    assert _panel().universe == ["AAPL", "SPY"]


def test_market_panel_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        _panel().as_of = dt.date(2021, 1, 1)
