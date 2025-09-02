"""
Module 6 - Scoring & Evaluation Script

Generates 72-hour forecasts using the trained model and evaluates performance
on the last 144 hours. This is the production-facing step of the pipeline.

Usage:
    python scripts/run_scoring.py

Output:
    - All results saved in run-specific directory: reports/scoring_YYYYMMDD_HHMM/
      - Forecast results: forecast.parquet
      - Progress log: progress.json
      - Scoring summary: scoring_summary.json
      - Metrics: metrics.json
      - Horizon metrics: metrics_by_horizon.csv
      - Residuals: residuals.parquet
      - Baseline metrics: baseline_metrics.json
      - HTML report: scoring_evaluation.html
      - Visualization plots: scoring_plots.png
    - Terminal summary with performance metrics
"""

import sys
import os
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from electricity_forecast.scoring import main

if __name__ == "__main__":
    main()

