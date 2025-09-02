"""
Script to run the Streamlit dashboard for the electricity forecasting system.

This script launches the interactive dashboard that provides access to forecasts
and model evaluation results. The dashboard connects directly to artifacts 
produced by Module 6 (Scoring & Evaluation).

Usage:
    python scripts/run_dashboard.py
    # or
    streamlit run src/electricity_forecast/dashboards/app.py
"""

import sys
import os
from pathlib import Path

# Add src to path for imports
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

if __name__ == "__main__":
    # Import and run the dashboard
    from electricity_forecast.dashboards.app import main
    main()

