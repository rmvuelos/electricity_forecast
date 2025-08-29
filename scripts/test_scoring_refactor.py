"""
Test script for the refactored scoring module.

This script tests the new modular scoring architecture to ensure all components
work together correctly.
"""

import sys
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from elec_forecast_v4.scoring import ScoringEngine
from elec_forecast_v4.scoring.utils import setup_logger, format_metric, safe_float_format


def test_utility_functions():
    """Test utility functions for formatting and safety."""
    print("Testing utility functions...")
    
    # Test format_metric
    assert format_metric(123.456, ".0f") == "123"
    assert format_metric(None, ".0f") == "N/A"
    assert format_metric(float('nan'), ".0f") == "N/A"
    
    # Test safe_float_format
    assert safe_float_format(123.456, ".1f") == "123.5"
    assert safe_float_format(None, ".1f") == "N/A"
    
    print("✓ Utility functions work correctly")


def test_scoring_engine_initialization():
    """Test that the scoring engine can be initialized."""
    print("Testing scoring engine initialization...")
    
    try:
        # Create logger
        logger = setup_logger("test_scoring", "INFO")
        
        # Initialize engine
        engine = ScoringEngine(logger=logger)
        
        # Check that run directory was created
        assert engine.run_dir.exists()
        assert engine.run_id.startswith("scoring_")
        
        print(f"✓ Scoring engine initialized with run ID: {engine.run_id}")
        print(f"✓ Run directory created: {engine.run_dir}")
        
        return engine
        
    except Exception as e:
        print(f"✗ Failed to initialize scoring engine: {e}")
        raise


def test_feature_engineering_import():
    """Test that feature engineering components can be imported."""
    print("Testing feature engineering imports...")
    
    try:
        from elec_forecast_v4.scoring.features import ScoringFeatureEngineer
        from elec_forecast_v4.scoring.evaluation import evaluate_model_performance
        from elec_forecast_v4.scoring.reporting import generate_html_report
        from elec_forecast_v4.scoring.artifacts import ScoringArtifacts
        
        print("✓ All scoring modules imported successfully")
        
    except ImportError as e:
        print(f"✗ Failed to import scoring modules: {e}")
        raise


def main():
    """Run all tests."""
    print("=" * 60)
    print("TESTING REFACTORED SCORING MODULE")
    print("=" * 60)
    
    try:
        # Test utility functions
        test_utility_functions()
        
        # Test imports
        test_feature_engineering_import()
        
        # Test engine initialization
        engine = test_scoring_engine_initialization()
        
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED! ✅")
        print("=" * 60)
        print("\nThe refactored scoring module is ready to use.")
        print(f"Run directory structure: {engine.run_dir}")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
