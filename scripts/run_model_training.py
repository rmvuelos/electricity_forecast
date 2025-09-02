"""
Script to run Module 5 - Model Training

This script trains a single global LightGBM regressor for 72-hour electricity demand forecasting.
Supports optional hyperparameter tuning via Optuna and comprehensive model evaluation.

Usage:
    python scripts/run_model_training.py

Output:
    - Trained model: models/model_lgbm_global_YYYYMMDD_HHMM.pkl
    - Model metadata: models/model_metadata.json
    - HTML report: reports/model_training.html
    - Optuna best params (if tuning enabled): reports/optuna_best_params.yaml
    - Optuna full results (if tuning enabled): reports/optuna_full_results.json
    - Terminal summary with performance metrics and feature importance
"""

import sys
import os
from pathlib import Path

# Add the src directory to the Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from electricity_forecast.model_training import main

if __name__ == "__main__":
    main()
