#!/usr/bin/env python3
"""
Standalone script to run Module 3 - EDA2 (Advanced Analysis).

This script can be run independently to perform combined analysis of electricity demand
and weather data, identifying relationships and patterns across datasets.
"""

import sys
from pathlib import Path

# Add the src directory to the Python path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from electricity_forecast.eda2 import main

if __name__ == "__main__":
    main()
