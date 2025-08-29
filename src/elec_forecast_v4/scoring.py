"""
Scoring & Evaluation Module - Global Direct Model

Generates 72-hour forecasts using the trained global direct model and evaluates performance
on the last 144 hours. This is the production-facing step of the pipeline.

This module has been refactored to use the Global Direct Model approach with:
- Issue-time lags instead of target-time lags
- Single global model for all horizons
- Unified feature engineering for training and forecasting
- No feature engineering mismatch between training and serving
"""

from .scoring.engine import GlobalDirectScoringEngine


def main():
    """Main function to run scoring and evaluation."""
    print("Starting Module 6 - Global Direct Scoring & Evaluation...")
    
    # Initialize scoring engine
    engine = GlobalDirectScoringEngine()
    
    try:
        # Run scoring
        artifacts = engine.run_scoring()
        
        print("Global Direct Scoring and evaluation completed successfully!")
        print(f"Results saved to: {engine.run_dir}")
        
    except Exception as e:
        print(f"Scoring failed: {e}")
        raise


if __name__ == "__main__":
    main()
