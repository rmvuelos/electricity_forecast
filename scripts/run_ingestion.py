#!/usr/bin/env python3
"""
Standalone script to run Module 1 - Data Ingestion.

This script can be run independently to fetch and store electricity demand
and weather data without requiring the full pipeline.
"""

import sys
from pathlib import Path

# Add the src directory to the Python path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from electricity_forecast.data_ingestion import main

if __name__ == "__main__":
    main()
