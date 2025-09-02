"""
Script to generate a feature types report

This script reads the processed features and creates a JSON report mapping
feature names to their Python data types as strings.

Usage:
    python scripts/generate_feature_types_report.py

Output:
    - Feature types report: reports/feature_types.json
"""

import sys
import json
import pandas as pd
from pathlib import Path

# Add the src directory to the Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from electricity_forecast.config import config


def main():
    """Generate feature types report."""
    print("Generating feature types report...")
    
    # Load processed features
    features_path = Path(config.data_dir).parent / "processed" / "features.parquet"
    
    if not features_path.exists():
        print(f"Error: Features file not found at {features_path}")
        return
    
    # Read the features
    df = pd.read_parquet(features_path)
    
    # Create feature types mapping
    feature_types = {}
    for column in df.columns:
        feature_types[column] = str(df[column].dtype)
    
    # Save to JSON
    output_path = Path(config.reports_dir) / "feature_types.json"
    with open(output_path, 'w') as f:
        json.dump(feature_types, f, indent=2)
    
    print(f"Feature types report saved to: {output_path}")
    print(f"Total features analyzed: {len(feature_types)}")


if __name__ == "__main__":
    main()
