"""
Scoring & Evaluation Module

Generates 72-hour forecasts using the trained model and evaluates performance
on the last 144 hours. This is the production-facing step of the pipeline.

This module has been refactored to use a modular architecture with:
- Separation of concerns (orchestration, features, evaluation, reporting)
- Consolidated feature engineering to prevent training/serving skew
- Safe formatting utilities to eliminate runtime errors
- Standardized logging and artifact management
- Vectorized feature generation for improved performance
"""

from .scoring import ScoringEngine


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


if __name__ == "__main__":
    main()
