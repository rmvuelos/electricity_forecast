"""
Script to run EDA2b - Deep Exploratory Analysis

This script performs deep exploratory analysis on electricity demand and weather data,
building on the insights from EDA2 to explore second-order patterns and conditional relationships.

Usage:
    python scripts/run_eda2b.py

Output:
    - Comprehensive HTML report: reports/eda2b.html
    - Analysis plots: reports/plots/eda2b_*.png
    - Log file: logs/eda2b_YYYYMMDD.log
"""

import sys
import os
from pathlib import Path

# Add the src directory to the Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from electricity_forecast.eda2b import main

if __name__ == "__main__":
    main()
