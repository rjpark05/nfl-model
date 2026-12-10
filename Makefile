# Weekly workflow (in season):
#   Tue/Wed:  make score      # grade last week's logged projections
#   Thu a.m.: make predict    # refresh data, log this week's projections, then commit predictions/
#   anytime:  make dashboard  # interactive charts at http://localhost:8501
# Override with: make setup PYTHON=/path/to/python3.12
PYTHON ?= python3.12
PY := .venv/bin/python

.PHONY: setup backfill update db predict score backtest test new-season dashboard

setup:
	$(PYTHON) -m venv .venv && $(PY) -m pip install -r requirements.txt
backfill:          ## raw data 2018 -> current season, then build DuckDB
	$(PY) -m scripts.backfill
update:            ## refresh the current season
	$(PY) -m scripts.update_season
db:                ## rebuild DuckDB from raw only
	$(PY) -c "from scripts._common import setup_logging; setup_logging(); from src.ingest.build_db import build; build()"
predict:           ## log projections for the current week (SEASON=, WEEK= to override)
	$(PY) -m scripts.predict_week $(if $(SEASON),--season $(SEASON)) $(if $(WEEK),--week $(WEEK))
score:             ## score last week (SEASON=, WEEK= to override)
	$(PY) -m scripts.score_week $(if $(SEASON),--season $(SEASON)) $(if $(WEEK),--week $(WEEK))
backtest:
	$(PY) -m scripts.backtest
dashboard:         ## Streamlit dashboard (projections, backtest, live scores)
	$(PY) -m streamlit run dashboard/app.py
test:
	$(PY) -m pytest -q
new-season:        ## e.g. make new-season SEASON=2027
	$(PY) -m scripts.update_season --season $(SEASON)
