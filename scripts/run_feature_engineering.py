"""
Script to run Module 4 - Feature Engineering

This script creates a lean, curated feature set for 72-hour hourly forecasts,
grounded in EDA/EDA2/EDA2b insights. Features include calendar features, 
Fourier terms, lag features, weather features, and interactions.

Usage:
    python scripts/run_feature_engineering.py

Output:
    - Feature matrix: data/processed/features.parquet
    - Feature registry (JSON): reports/feature_registry.json
    - Feature registry (text): reports/feature_registry.txt
    - Terminal summary with feature counts and sample data
"""

import sys
import os
from pathlib import Path

# Add the src directory to the Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from electricity_forecast.feature_engineering import main

if __name__ == "__main__":
    main()
