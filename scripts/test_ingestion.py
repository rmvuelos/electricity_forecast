#!/usr/bin/env python3
"""
Test script for Module 1 - Data Ingestion.

This script demonstrates the functionality of the data ingestion module
with different configuration options.
"""

import sys
from pathlib import Path

# Add the src directory to the Python path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from electricity_forecast.data_ingestion import main, get_date_range, setup_logging
from electricity_forecast.config import config
import pandas as pd


def test_date_range():
    """Test the date range calculation functionality."""
    print("Testing date range calculation...")
    
    # Test last_n_days mode
    start_date, end_date = get_date_range()
    print(f"Last {config.ingestion_last_n_days} days: {start_date.date()} to {end_date.date()}")
    
    # Test range mode (if configured)
    if config.ingestion_mode == "range" and config.ingestion_from and config.ingestion_to:
        print(f"Range mode: {config.ingestion_from} to {config.ingestion_to}")


def test_data_reading():
    """Test reading the generated data files."""
    print("\nTesting data file reading...")
    
    # Check if data files exist
    ree_file = Path(config.data_dir) / "ree.parquet"
    weather_file = Path(config.data_dir) / "weather.parquet"
    
    if ree_file.exists():
        ree_df = pd.read_parquet(ree_file)
        print(f"REE data: {len(ree_df)} records, columns: {ree_df.columns.tolist()}")
        print(f"Date range: {ree_df['timestamp'].min()} to {ree_df['timestamp'].max()}")
        print(f"Demand range: {ree_df['demand_mw'].min():.1f} - {ree_df['demand_mw'].max():.1f} MW")
    else:
        print("REE data file not found")
    
    if weather_file.exists():
        weather_df = pd.read_parquet(weather_file)
        print(f"Weather data: {len(weather_df)} records, columns: {weather_df.columns.tolist()}")
        print(f"Date range: {weather_df['timestamp'].min()} to {weather_df['timestamp'].max()}")
        print(f"Temperature range: {weather_df['temperature_celsius'].min():.1f} - {weather_df['temperature_celsius'].max():.1f} °C")
    else:
        print("Weather data file not found")


def main_test():
    """Main test function."""
    print("="*60)
    print("MODULE 1 - DATA INGESTION TEST")
    print("="*60)
    
    # Test configuration
    print(f"Configuration:")
    print(f"  - Data directory: {config.data_dir}")
    print(f"  - Ingestion mode: {config.ingestion_mode}")
    print(f"  - Use mock data: {config.use_mock_data}")
    print(f"  - HTTP timeout: {config.http_timeout_seconds}s")
    print(f"  - Max retries: {config.http_max_retries}")
    
    # Test date range calculation
    test_date_range()
    
    # Test data reading
    test_data_reading()
    
    print("\n" + "="*60)
    print("Test completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main_test()
