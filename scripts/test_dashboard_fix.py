"""
Test script for dashboard fixes.

This script tests that the dashboard can properly handle the new scoring module
file structure and safe formatting utilities.
"""

import sys
from pathlib import Path
import json
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from electricity_forecast.scoring.utils import format_metric, safe_float_format


def test_formatting_utilities():
    """Test that formatting utilities work correctly."""
    print("Testing formatting utilities...")
    
    # Test format_metric
    assert format_metric(123.456, ".0f") == "123"
    assert format_metric(None, ".0f") == "N/A"
    assert format_metric(float('nan'), ".0f") == "N/A"
    
    # Test safe_float_format
    assert safe_float_format(123.456, ".1f") == "123.5"
    assert safe_float_format(None, ".1f") == "N/A"
    
    print("✓ Formatting utilities work correctly")


def test_dashboard_imports():
    """Test that dashboard can import the scoring utilities."""
    print("Testing dashboard imports...")
    
    try:
        # Test that dashboard can import the utilities
        from electricity_forecast.dashboards.app import DashboardApp
        print("✓ Dashboard imports work correctly")
        
        # Test that we can create a dashboard instance
        app = DashboardApp()
        print("✓ Dashboard instance created successfully")
        
    except ImportError as e:
        print(f"✗ Failed to import dashboard: {e}")
        raise


def test_dataframe_creation():
    """Test that DataFrames with formatted values work correctly."""
    print("Testing DataFrame creation...")
    
    # Create a DataFrame with formatted values (like the dashboard does)
    comparison_data = [
        {
            'Metric': 'Overall MAE',
            'Model': format_metric(123.45, ".0f"),
            'Naive': format_metric(150.67, ".0f"),
            'Seasonal Naive': format_metric(140.23, ".0f")
        },
        {
            'Metric': 'Overall RMSE',
            'Model': format_metric(180.12, ".0f"),
            'Naive': format_metric(None, ".0f"),
            'Seasonal Naive': format_metric(200.45, ".0f")
        }
    ]
    
    df = pd.DataFrame(comparison_data)
    
    # Verify the DataFrame was created correctly
    assert len(df) == 2
    assert 'Model' in df.columns
    assert 'Naive' in df.columns
    assert 'Seasonal Naive' in df.columns
    
    # Check that 'N/A' values are strings, not causing type issues
    assert df.loc[1, 'Naive'] == 'N/A'
    
    print("✓ DataFrame creation works correctly")


def main():
    """Run all tests."""
    print("=" * 60)
    print("TESTING DASHBOARD FIXES")
    print("=" * 60)
    
    try:
        test_formatting_utilities()
        test_dashboard_imports()
        test_dataframe_creation()
        
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED! ✅")
        print("=" * 60)
        print("\nThe dashboard fixes are working correctly.")
        print("- Safe formatting utilities prevent 'N/A' string issues")
        print("- Dashboard can import and use the new scoring module")
        print("- DataFrames with formatted values work properly")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
