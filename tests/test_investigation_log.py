"""T5.3: eval/investigator_log.jsonl records (Design §12.0 "Instrumentation")."""

from __future__ import annotations

import datetime as dt
import json
import math

import numpy as np
import pandas as pd

from riskpilot.adapters.investigation_log import InvestigationLog, investigation_record, jsonable
from riskpilot.models import AnomalyRecord, BacktestResult, InvestigationResult, ToolCall

BACKTEST = BacktestResult(
    ticker="NVDA", confidence=0.95, n_days=504, n_breaches=40, expected_breaches=25.2,
    breach_rate=0.079, lr_uc=7.1, p_value_uc=0.008, lr_ind=float("nan"), p_value_ind=1.0,
    independent=True, status="miscalibrated", low_power_warning=False, note=None,
    breach_dates=[dt.date(2018, 10, 10), dt.date(2018, 11, 16)],
)  # fmt: skip
ANOMALY = AnomalyRecord("NVDA", dt.date(2018, 11, 16), "zscore", "return", -0.2077, -5.97, "high", "both")
CALL = ToolCall("recompute_vol", {"ticker": "NVDA", "date": "2018-11-16"}, "vol up", {"vol_20d": 0.9}, True, None)
RESULT = InvestigationResult("NVDA", "idiosyncratic", "medium", [CALL], "peers calm", 1, "concluded", "m/x")
PAYLOAD = {
    "ticker": "NVDA",
    "priority": "high",
    "trigger": {"path": "a", "anomaly": ANOMALY, "backtest": BACKTEST, "recent_since": pd.Timestamp("2018-11-12")},
    "snapshot": type("Snap", (), {"as_of": dt.date(2018, 11, 16)})(),
}


def test_jsonable_converts_dataclasses_dates_numpy_and_nan():
    out = jsonable({"a": ANOMALY, "x": np.float64(1.5), "n": np.int64(3), "bad": float("inf"), "t": (1, 2)})
    assert out["a"]["observed_on"] == "2018-11-16" and out["a"]["value"] == -0.2077
    assert out["x"] == 1.5 and isinstance(out["n"], int) and out["bad"] is None and out["t"] == [1, 2]
    json.dumps(out)


def test_record_has_every_field_the_eval_reads():
    rec = investigation_record(PAYLOAD, RESULT, hypothesis_trace=[("idiosyncratic", "medium")], elapsed_s=1.23456)
    json.dumps(rec)
    assert rec["as_of"] == "2018-11-16" and rec["ticker"] == "NVDA" and rec["priority"] == "high"
    assert rec["trigger"]["anomaly"]["metric"] == "return"
    assert rec["trigger"]["backtest"]["breach_dates"] == ["2018-10-10", "2018-11-16"]
    assert rec["trigger"]["backtest"]["lr_ind"] is None  # NaN is not valid JSON
    assert rec["trigger"]["recent_since"].startswith("2018-11-12")
    assert (rec["hypothesis"], rec["confidence"], rec["terminated_by"], rec["n_iterations"]) == (
        "idiosyncratic", "medium", "concluded", 1,
    )  # fmt: skip
    assert rec["evidence_chain"] == [
        {"tool": "recompute_vol", "args": {"ticker": "NVDA", "date": "2018-11-16"},
         "result_summary": "vol up", "result_values": {"vol_20d": 0.9},
         "changed_hypothesis": True, "error": None},
    ]  # fmt: skip
    assert rec["hypothesis_trace"] == [["idiosyncratic", "medium"]]
    assert rec["elapsed_s"] == 1.235 and rec["model"] == "m/x"


def test_log_appends_one_line_per_investigation(tmp_path):
    log = InvestigationLog(tmp_path / "sub" / "investigator_log.jsonl")
    log(PAYLOAD, RESULT)
    log(PAYLOAD, RESULT, elapsed_s=2.0)
    lines = log.path.read_text().splitlines()
    assert len(lines) == 2 and all(json.loads(line)["ticker"] == "NVDA" for line in lines)
    assert not any(math.isnan(v) for v in [json.loads(lines[1])["elapsed_s"]])


def test_log_failure_never_raises(tmp_path, caplog):
    log = InvestigationLog(tmp_path)  # a directory: the open fails
    log(PAYLOAD, RESULT)
    assert "could not write the investigator log" in caplog.text
