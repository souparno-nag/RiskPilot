# RiskPilot

A LangGraph risk-reporting pipeline: market data → deterministic risk math →
backtest → anomaly detection → an LLM investigator for escalated tickers →
commentary, review, and a deterministic guardrail → a Streamlit dashboard.

> Work in progress. See `specs/` for the requirements, design, and task list.

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then set OPENROUTER_API_KEY
```

## Tests

```bash
pytest
```
