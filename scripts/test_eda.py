#!/usr/bin/env python3
"""
Test script for Module 2 - EDA (Exploratory Data Analysis).

This script demonstrates the functionality of the EDA module
and validates the generated reports.
"""

import sys
from pathlib import Path

# Add the src directory to the Python path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from electricity_forecast.eda import load_datasets, analyze_dataset, setup_logging
from electricity_forecast.config import config
import pandas as pd


def test_data_loading():
    """Test the data loading functionality."""
    print("Testing data loading...")
    
    try:
        datasets = load_datasets(config.data_dir)
        print(f"✅ Successfully loaded {len(datasets)} datasets: {list(datasets.keys())}")
        
        for name, df in datasets.items():
            print(f"  - {name}: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        return datasets
    except Exception as e:
        print(f"❌ Failed to load datasets: {e}")
        return None


def test_analysis():
    """Test the analysis functionality."""
    print("\nTesting analysis functionality...")
    
    datasets = load_datasets(config.data_dir)
    if not datasets:
        return
    
    for dataset_name, df in datasets.items():
        print(f"\nAnalyzing {dataset_name}...")
        
        try:
            analysis = analyze_dataset(df, dataset_name)
            
            # Validate analysis results
            assert 'dimensions' in analysis
            assert 'columns' in analysis
            assert 'missing_values' in analysis
            assert 'numeric_columns' in analysis
            
            rows, cols = analysis['dimensions']
            missing_total = sum(analysis['missing_values'].values())
            
            print(f"  ✅ Analysis completed:")
            print(f"    - Dimensions: {rows:,} × {cols}")
            print(f"    - Columns: {len(analysis['columns'])}")
            print(f"    - Numeric columns: {len(analysis['numeric_columns'])}")
            print(f"    - Missing values: {missing_total:,}")
            
            if 'timestamp_column' in analysis:
                print(f"    - Time series: {analysis['timestamp_column']}")
                print(f"    - Granularity: {analysis['granularity']}")
            
        except Exception as e:
            print(f"  ❌ Analysis failed: {e}")


def test_report_files():
    """Test that report files were created correctly."""
    print("\nTesting report files...")
    
    reports_path = Path(config.reports_dir)
    if not reports_path.exists():
        print("❌ Reports directory not found")
        return
    
    # Check for HTML reports
    html_files = list(reports_path.glob("*_eda_report.html"))
    print(f"✅ Found {len(html_files)} HTML reports:")
    for html_file in html_files:
        print(f"  - {html_file.name}")
    
    # Check for plot directory
    plots_dir = reports_path / "plots"
    if plots_dir.exists():
        plot_files = list(plots_dir.glob("*.png"))
        print(f"✅ Found {len(plot_files)} plot files:")
        for plot_file in plot_files:
            print(f"  - {plot_file.name}")
    else:
        print("❌ Plots directory not found")


def test_html_content():
    """Test that HTML reports contain expected content."""
    print("\nTesting HTML report content...")
    
    reports_path = Path(config.reports_dir)
    html_files = list(reports_path.glob("*_eda_report.html"))
    
    for html_file in html_files:
        print(f"\nChecking {html_file.name}...")
        
        try:
            with open(html_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Check for expected HTML elements
            checks = [
                ("HTML structure", "<!DOCTYPE html>" in content),
                ("Title", "<title>" in content),
                ("Dataset overview", "Dataset Overview" in content),
                ("Column information", "Column Information" in content),
                ("Visualizations", "Visualizations" in content),
            ]
            
            all_passed = True
            for check_name, passed in checks:
                status = "✅" if passed else "❌"
                print(f"  {status} {check_name}")
                if not passed:
                    all_passed = False
            
            if all_passed:
                print(f"  ✅ All content checks passed for {html_file.name}")
            else:
                print(f"  ❌ Some content checks failed for {html_file.name}")
                
        except Exception as e:
            print(f"  ❌ Failed to read {html_file.name}: {e}")


def main_test():
    """Main test function."""
    print("="*60)
    print("MODULE 2 - EDA TEST")
    print("="*60)
    
    # Test configuration
    print(f"Configuration:")
    print(f"  - Data directory: {config.data_dir}")
    print(f"  - Reports directory: {config.reports_dir}")
    
    # Run tests
    test_data_loading()
    test_analysis()
    test_report_files()
    test_html_content()
    
    print("\n" + "="*60)
    print("Test completed!")
    print("="*60)


if __name__ == "__main__":
    main_test()
