"""
Test script to verify dashboard can load scoring data.

This script tests that the dashboard can properly load data from the new
run-specific scoring directories.
"""

import sys
from pathlib import Path
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from electricity_forecast.dashboards.app import DashboardApp


def test_data_loading():
    """Test that dashboard can load scoring data."""
    print("Testing dashboard data loading...")
    
    try:
        # Create dashboard instance
        app = DashboardApp()
        
        # Test loading evaluation data
        evaluation_data = app._load_evaluation_data()
        
        if evaluation_data is None:
            print("❌ No evaluation data found")
            return False
        
        # Check that we have the expected data
        metrics = evaluation_data.get('metrics', {})
        horizon_metrics = evaluation_data.get('horizon_metrics')
        residuals = evaluation_data.get('residuals')
        baseline = evaluation_data.get('baseline', {})
        summary = evaluation_data.get('summary', {})
        
        print(f"✓ Found metrics: {len(metrics)} keys")
        print(f"✓ Found horizon metrics: {horizon_metrics is not None}")
        print(f"✓ Found residuals: {residuals is not None}")
        print(f"✓ Found baseline: {len(baseline)} keys")
        print(f"✓ Found summary: {len(summary)} keys")
        
        # Check for specific metrics
        overall_metrics = metrics.get('overall_metrics', {})
        if 'mae' in overall_metrics:
            print(f"✓ MAE: {overall_metrics['mae']}")
        if 'rmse' in overall_metrics:
            print(f"✓ RMSE: {overall_metrics['rmse']}")
        
        # Check baseline metrics
        if 'naive_mae' in baseline:
            print(f"✓ Naive MAE: {baseline['naive_mae']}")
        if 'seasonal_naive_mae' in baseline:
            print(f"✓ Seasonal Naive MAE: {baseline['seasonal_naive_mae']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return False


def test_forecast_data_loading():
    """Test that dashboard can load forecast data."""
    print("Testing forecast data loading...")
    
    try:
        # Create dashboard instance
        app = DashboardApp()
        
        # Test loading forecast data
        forecast_data = app._load_latest_forecast()
        
        if forecast_data is None:
            print("❌ No forecast data found")
            return False
        
        forecast_df = forecast_data.get('forecast_df')
        if forecast_df is not None:
            print(f"✓ Found forecast data: {len(forecast_df)} rows")
            print(f"✓ Forecast columns: {list(forecast_df.columns)}")
            return True
        else:
            print("❌ No forecast DataFrame found")
            return False
        
    except Exception as e:
        print(f"❌ Error loading forecast data: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("TESTING DASHBOARD DATA LOADING")
    print("=" * 60)
    
    try:
        # Test evaluation data loading
        eval_success = test_data_loading()
        
        print("\n" + "-" * 40)
        
        # Test forecast data loading
        forecast_success = test_forecast_data_loading()
        
        print("\n" + "=" * 60)
        if eval_success and forecast_success:
            print("ALL TESTS PASSED! ✅")
            print("=" * 60)
            print("\nThe dashboard can successfully load data from the new scoring structure.")
            print("- Evaluation data is being found and loaded correctly")
            print("- Forecast data is being found and loaded correctly")
            print("- The dashboard should now display values properly")
        else:
            print("SOME TESTS FAILED! ❌")
            print("=" * 60)
            print("\nThere are issues with data loading that need to be addressed.")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
