"""
Module 6 - Scoring & Evaluation Script

Generates 72-hour forecasts using the trained model and evaluates performance
on the last 144 hours. This is the production-facing step of the pipeline.

Usage:
    python scripts/run_scoring.py

Output:
    - Forecast results: data/forecasts/forecast_YYYYMMDD_HHMM.parquet
    - Progress log: data/forecasts/progress_YYYYMMDD_HHMM.json
    - Scoring summary: reports/scoring_summary.json
    - Metrics: reports/metrics_latest.json
    - Horizon metrics: reports/metrics_by_horizon.csv
    - Residuals: reports/residuals_latest.parquet
    - Baseline metrics: reports/baseline_metrics.json
    - HTML report: reports/scoring_evaluation.html
    - Terminal summary with performance metrics
"""

import sys
import os
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from elec_forecast_v4.scoring import main

if __name__ == "__main__":
    main()

