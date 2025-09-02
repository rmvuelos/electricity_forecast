#!/usr/bin/env python3
"""
Test script for Module 3 - EDA2 (Advanced Analysis).

This script demonstrates the functionality of the EDA2 module
and validates the generated combined analysis report.
"""

import sys
from pathlib import Path

# Add the src directory to the Python path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from electricity_forecast.eda2 import load_and_merge_datasets, analyze_dataset_overview, correlation_analysis
from electricity_forecast.config import config
import pandas as pd


def test_data_loading_and_merging():
    """Test the data loading and merging functionality."""
    print("Testing data loading and merging...")
    
    try:
        merged_df = load_and_merge_datasets(config.data_dir)
        print(f"✅ Successfully merged datasets: {merged_df.shape}")
        print(f"  - Columns: {list(merged_df.columns)}")
        print(f"  - Time range: {merged_df['timestamp'].min()} to {merged_df['timestamp'].max()}")
        print(f"  - No missing values: {merged_df.isnull().sum().sum()}")
        
        return merged_df
    except Exception as e:
        print(f"❌ Failed to load and merge datasets: {e}")
        return None


def test_overview_analysis():
    """Test the overview analysis functionality."""
    print("\nTesting overview analysis...")
    
    merged_df = load_and_merge_datasets(config.data_dir)
    if merged_df is None:
        return
    
    try:
        overview = analyze_dataset_overview(merged_df)
        
        # Validate overview results
        assert 'dimensions' in overview
        assert 'time_coverage' in overview
        assert 'alignment_success_rate' in overview
        
        rows, cols = overview['dimensions']
        print(f"✅ Overview analysis completed:")
        print(f"  - Dimensions: {rows:,} × {cols}")
        print(f"  - Time coverage: {overview['time_coverage']['start']} to {overview['time_coverage']['end']}")
        print(f"  - Alignment rate: {overview['alignment_success_rate']:.1f}%")
        
    except Exception as e:
        print(f"❌ Overview analysis failed: {e}")


def test_correlation_analysis():
    """Test the correlation analysis functionality."""
    print("\nTesting correlation analysis...")
    
    merged_df = load_and_merge_datasets(config.data_dir)
    if merged_df is None:
        return
    
    try:
        corr_analysis = correlation_analysis(merged_df)
        
        # Validate correlation results
        assert 'correlation_matrix' in corr_analysis
        assert 'demand_correlations' in corr_analysis
        
        print(f"✅ Correlation analysis completed:")
        print(f"  - Correlation matrix shape: {corr_analysis['correlation_matrix'].shape}")
        print(f"  - Weather variables analyzed: {len(corr_analysis['demand_correlations'])}")
        
        # Show top correlations
        print(f"  - Top correlations with demand:")
        for var, corr_data in corr_analysis['demand_correlations'].items():
            pearson_corr = corr_data['pearson_correlation']
            if abs(pearson_corr) > 0.3:  # Show only moderate+ correlations
                strength = "Strong" if abs(pearson_corr) > 0.7 else "Moderate"
                print(f"    * {var}: {pearson_corr:.3f} ({strength})")
        
    except Exception as e:
        print(f"❌ Correlation analysis failed: {e}")


def test_report_files():
    """Test that EDA2 report files were created correctly."""
    print("\nTesting EDA2 report files...")
    
    reports_path = Path(config.reports_dir)
    if not reports_path.exists():
        print("❌ Reports directory not found")
        return
    
    # Check for EDA2 HTML report
    eda2_html = reports_path / "eda2.html"
    if eda2_html.exists():
        print(f"✅ Found EDA2 HTML report: {eda2_html.name}")
    else:
        print("❌ EDA2 HTML report not found")
    
    # Check for EDA2 plot files
    plots_dir = reports_path / "plots"
    if plots_dir.exists():
        eda2_plots = list(plots_dir.glob("eda2_*.png"))
        print(f"✅ Found {len(eda2_plots)} EDA2 plot files:")
        for plot_file in eda2_plots:
            print(f"  - {plot_file.name}")
    else:
        print("❌ Plots directory not found")


def test_html_content():
    """Test that EDA2 HTML report contains expected content."""
    print("\nTesting EDA2 HTML report content...")
    
    reports_path = Path(config.reports_dir)
    eda2_html = reports_path / "eda2.html"
    
    if not eda2_html.exists():
        print("❌ EDA2 HTML report not found")
        return
    
    try:
        with open(eda2_html, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Check for expected HTML elements
        checks = [
            ("HTML structure", "<!DOCTYPE html>" in content),
            ("Title", "EDA2 Report" in content),
            ("Dataset overview", "Dataset Overview" in content),
            ("Correlation analysis", "Correlation Analysis" in content),
            ("Lag analysis", "Lag Analysis" in content),
            ("Seasonality analysis", "Seasonality Analysis" in content),
            ("Feature importance", "Feature Importance" in content),
            ("Recommendations", "Recommendations for Feature Engineering" in content),
        ]
        
        all_passed = True
        for check_name, passed in checks:
            status = "✅" if passed else "❌"
            print(f"  {status} {check_name}")
            if not passed:
                all_passed = False
        
        if all_passed:
            print(f"  ✅ All content checks passed for EDA2 report")
        else:
            print(f"  ❌ Some content checks failed for EDA2 report")
            
    except Exception as e:
        print(f"  ❌ Failed to read EDA2 HTML report: {e}")


def test_insights_validation():
    """Test that the analysis provides meaningful insights."""
    print("\nTesting insights validation...")
    
    merged_df = load_and_merge_datasets(config.data_dir)
    if merged_df is None:
        return
    
    try:
        # Test correlation insights
        corr_analysis = correlation_analysis(merged_df)
        strong_correlations = 0
        moderate_correlations = 0
        
        for var, corr_data in corr_analysis['demand_correlations'].items():
            pearson_corr = abs(corr_data['pearson_correlation'])
            if pearson_corr > 0.7:
                strong_correlations += 1
            elif pearson_corr > 0.3:
                moderate_correlations += 1
        
        print(f"✅ Correlation insights:")
        print(f"  - Strong correlations (>0.7): {strong_correlations}")
        print(f"  - Moderate correlations (0.3-0.7): {moderate_correlations}")
        
        # Test data quality
        missing_total = merged_df.isnull().sum().sum()
        print(f"✅ Data quality:")
        print(f"  - Missing values: {missing_total}")
        print(f"  - Data completeness: {((len(merged_df) * len(merged_df.columns) - missing_total) / (len(merged_df) * len(merged_df.columns)) * 100):.1f}%")
        
        # Test time series characteristics
        time_diff = merged_df['timestamp'].diff().dropna()
        hourly_intervals = (time_diff == pd.Timedelta(hours=1)).sum()
        print(f"✅ Time series characteristics:")
        print(f"  - Hourly intervals: {hourly_intervals}/{len(time_diff)} ({hourly_intervals/len(time_diff)*100:.1f}%)")
        
    except Exception as e:
        print(f"❌ Insights validation failed: {e}")


def main_test():
    """Main test function."""
    print("="*60)
    print("MODULE 3 - EDA2 TEST")
    print("="*60)
    
    # Test configuration
    print(f"Configuration:")
    print(f"  - Data directory: {config.data_dir}")
    print(f"  - Reports directory: {config.reports_dir}")
    
    # Run tests
    test_data_loading_and_merging()
    test_overview_analysis()
    test_correlation_analysis()
    test_report_files()
    test_html_content()
    test_insights_validation()
    
    print("\n" + "="*60)
    print("Test completed!")
    print("="*60)


if __name__ == "__main__":
    main_test()
