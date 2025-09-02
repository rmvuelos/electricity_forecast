"""
Scoring Artifacts

Defines dataclasses for scoring results and artifacts to ensure consistent data structures.
"""

from dataclasses import dataclass
from typing import Dict, List, Any, Optional
from datetime import datetime
import pandas as pd


@dataclass
class ForecastResults:
    """Results from forecast generation."""
    forecast_df: pd.DataFrame
    latest_demand: datetime
    latest_weather: datetime
    forecast_start: datetime
    forecast_end: datetime
    model_path: str
    model_version: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'forecast_start': self.forecast_start.isoformat(),
            'forecast_end': self.forecast_end.isoformat(),
            'latest_demand': self.latest_demand.isoformat(),
            'latest_weather': self.latest_weather.isoformat(),
            'model_path': self.model_path,
            'model_version': self.model_version,
            'forecast_count': len(self.forecast_df)
        }


@dataclass
class EvaluationResults:
    """Results from model evaluation."""
    overall_metrics: Dict[str, float]
    horizon_metrics: Dict[int, Dict[str, float]]
    baseline_metrics: Dict[str, float]
    residuals_df: pd.DataFrame
    evaluation_start: datetime
    evaluation_end: datetime
    evaluation_samples: int
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'overall_metrics': self.overall_metrics,
            'baseline_metrics': self.baseline_metrics,
            'evaluation_start': self.evaluation_start.isoformat(),
            'evaluation_end': self.evaluation_end.isoformat(),
            'evaluation_samples': self.evaluation_samples,
            'horizon_count': len(self.horizon_metrics)
        }


@dataclass
class ScoringArtifacts:
    """All artifacts from a scoring run."""
    run_id: str
    timestamp: datetime
    forecast_results: ForecastResults
    evaluation_results: EvaluationResults
    model_metadata: Dict[str, Any]
    saved_files: Dict[str, str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'run_id': self.run_id,
            'timestamp': self.timestamp.isoformat(),
            'forecast_results': self.forecast_results.to_dict(),
            'evaluation_results': self.evaluation_results.to_dict(),
            'model_metadata': self.model_metadata,
            'saved_files': self.saved_files
        }
