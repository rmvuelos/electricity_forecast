"""
Scoring Module

Provides functionality for generating forecasts and evaluating model performance.
"""

from .engine import ScoringEngine
from .artifacts import ScoringArtifacts, EvaluationResults, ForecastResults
from .utils import format_metric, safe_float_format

def main():
    """Main function to run scoring and evaluation."""
    print("Starting Module 6 - Scoring & Evaluation...")
    
    # Initialize scoring engine
    engine = ScoringEngine()
    
    try:
        # Run scoring
        artifacts = engine.run_scoring()
        
        print("Scoring and evaluation completed successfully!")
        print(f"Results saved to: {engine.run_dir}")
        
    except Exception as e:
        print(f"Scoring failed: {e}")
        raise

__all__ = [
    'ScoringEngine',
    'ScoringArtifacts', 
    'EvaluationResults',
    'ForecastResults',
    'format_metric',
    'safe_float_format',
    'main'
]
