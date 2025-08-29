"""
Scoring Engine - Global Direct Model

Main orchestration engine for scoring and evaluation operations using the global direct model.
Uses issue-time lags and a single global model for all horizons.
"""

import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime, timedelta
import logging

from ..config import config
from ..feature_engineering import GlobalDirectFeatureEngineer
from .artifacts import ScoringArtifacts, EvaluationResults, ForecastResults
from .evaluation import (
    evaluate_model_performance, 
    calculate_baseline_metrics,
    create_residuals_dataframe,
    calculate_improvement_metrics,
    prepare_evaluation_data
)
from .reporting import generate_html_report, print_summary
from .utils import (
    setup_logger, 
    create_run_directory, 
    save_json_artifact, 
    load_json_artifact
)


class GlobalDirectScoringEngine:
    """Main engine for generating forecasts and evaluating model performance using global direct model."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize the scoring engine.
        
        Args:
            logger: Optional logger instance. If None, creates a new one.
        """
        # Setup logging
        self.logger = logger or setup_logger(__name__, config.log_level)
        
        # Configuration
        self.forecast_horizon = config.scoring_forecast_horizon
        self.evaluation_window = config.scoring_evaluation_window
        self.evaluation_metrics = config.scoring_evaluation_metrics
        
        # Determine as-of timestamp
        if config.scoring_as_of:
            self.as_of = pd.to_datetime(config.scoring_as_of)
        else:
            self.as_of = pd.Timestamp.now()
        
        # Initialize feature engineer
        self.feature_engineer = GlobalDirectFeatureEngineer()
        
        # Create run-specific directories
        self.run_id = f"scoring_global_direct_{datetime.now().strftime('%Y%m%d_%H%M')}"
        self.run_dir = create_run_directory(Path(config.scoring_reports_out), self.run_id)
        
        # Setup paths
        self.models_dir = Path(config.scoring_models_in)
        self.data_dir = Path(config.data_dir)
        
        self.logger.info(f"Initialized GlobalDirectScoringEngine with run ID: {self.run_id}")
    
    def run_scoring(self) -> ScoringArtifacts:
        """
        Main method to run scoring and evaluation.
        
        Returns:
            ScoringArtifacts with all results and metadata
        """
        self.logger.info("Starting Module 6 - Global Direct Scoring & Evaluation")
        
        try:
            # Load global model
            model, model_metadata = self._load_global_model()
            
            # Load and prepare data
            raw_data = self._load_raw_data()
            
            # Generate forecasts
            forecast_results = self._generate_forecasts(model, raw_data, model_metadata)
            
            # Evaluate performance
            evaluation_results = self._evaluate_performance(model, raw_data)
            
            # Save results
            saved_files = self._save_results(forecast_results, evaluation_results, model_metadata)
            
            # Generate HTML report
            report_path = generate_html_report(
                forecast_results, evaluation_results, model_metadata, self.run_dir, self.logger
            )
            saved_files['html_report'] = report_path
            
            # Print summary
            print_summary(forecast_results, evaluation_results, model_metadata, self.logger)
            
            # Create artifacts
            artifacts = ScoringArtifacts(
                run_id=self.run_id,
                timestamp=datetime.now(),
                forecast_results=forecast_results,
                evaluation_results=evaluation_results,
                model_metadata=model_metadata,
                saved_files=saved_files
            )
            
            self.logger.info("Global Direct Scoring and evaluation completed successfully!")
            return artifacts
            
        except Exception as e:
            self.logger.error(f"Scoring failed: {e}")
            raise
    
    def _load_global_model(self) -> Tuple[Any, Dict[str, Any]]:
        """Load the global direct model."""
        # Try to load the global direct model first
        model_files = list(self.models_dir.glob("model_global_direct_*.pkl"))
        
        if not model_files:
            # Fallback to legacy global model
            model_files = list(self.models_dir.glob("model_lgbm_global_*.pkl"))
            if not model_files:
                raise FileNotFoundError(f"No global model files found in {self.models_dir}")
        
        latest_model_file = max(model_files, key=lambda x: x.stat().st_mtime)
        
        # Load model
        with open(latest_model_file, 'rb') as f:
            model = pickle.load(f)
        
        # Load metadata
        metadata_file = self.models_dir / "model_metadata_global_direct.json"
        if not metadata_file.exists():
            # Fallback to legacy metadata
            metadata_file = self.models_dir / "model_metadata.json"
        
        if metadata_file.exists():
            model_metadata = load_json_artifact(metadata_file, self.logger)
        else:
            model_metadata = {
                'model_path': str(latest_model_file),
                'model_type': 'Global Direct (Issue-Time Lags)',
                'training_date': datetime.now().isoformat()
            }
        
        self.logger.info(f"Loaded global model: {latest_model_file}")
        return model, model_metadata
    
    def _load_raw_data(self) -> Dict[str, pd.DataFrame]:
        """Load raw demand and weather data."""
        # Load demand data
        demand_path = self.data_dir / "ree.parquet"
        if not demand_path.exists():
            raise FileNotFoundError(f"Demand data not found at {demand_path}")
        
        demand_df = pd.read_parquet(demand_path)
        demand_df['timestamp'] = pd.to_datetime(demand_df['timestamp'])
        
        # Load weather data
        weather_path = self.data_dir / "weather.parquet"
        if not weather_path.exists():
            raise FileNotFoundError(f"Weather data not found at {weather_path}")
        
        weather_df = pd.read_parquet(weather_path)
        weather_df['timestamp'] = pd.to_datetime(weather_df['timestamp'])
        
        self.logger.info(f"Loaded demand data: {len(demand_df)} rows")
        self.logger.info(f"Loaded weather data: {len(weather_df)} rows")
        
        return {
            'demand': demand_df,
            'weather': weather_df
        }
    
    def _generate_forecasts(self, model: Any, raw_data: Dict[str, pd.DataFrame], 
                          model_metadata: Dict[str, Any]) -> ForecastResults:
        """Generate forecasts using the global direct model."""
        self.logger.info("Generating forecasts using global direct model...")
        
        # Get latest data timestamp
        latest_demand = raw_data['demand']['timestamp'].max()
        latest_weather = raw_data['weather']['timestamp'].max()
        
        # Generate future timestamps for forecast
        forecast_start = latest_demand + timedelta(hours=1)
        forecast_timestamps = pd.date_range(
            start=forecast_start,
            periods=self.forecast_horizon,
            freq='H'
        )
        
        # Create features for forecasting using the unified feature builder
        # Use the latest timestamp as issue time and create features for each horizon
        issue_time = latest_demand
        horizons = list(range(1, self.forecast_horizon + 1))
        
        # Create one feature row per horizon (not Cartesian product)
        forecast_features = self.feature_engineer.create_features_unified_vectorized(
            raw_data['demand'],
            raw_data['weather'],
            issue_times=pd.Series([issue_time]),
            horizons=horizons
        )
        
        # Remove timestamp columns and target before making predictions
        feature_cols = [col for col in forecast_features.columns 
                       if col not in ['issue_timestamp', 'target_timestamp', 'target_demand_mw']]
        
        forecast_features_for_prediction = forecast_features[feature_cols]
        
        # Make predictions using the global model
        predictions = model.predict(forecast_features_for_prediction)
        
        # Ensure all arrays have the same length
        expected_length = self.forecast_horizon
        if len(predictions) != expected_length:
            self.logger.warning(f"Predictions length ({len(predictions)}) doesn't match expected length ({expected_length})")
            # Truncate or pad as needed
            if len(predictions) > expected_length:
                predictions = predictions[:expected_length]
            else:
                # Pad with the last prediction if shorter
                last_pred = predictions[-1] if len(predictions) > 0 else 0
                predictions = np.append(predictions, [last_pred] * (expected_length - len(predictions)))
        
        # Create forecast results
        forecast_df = pd.DataFrame({
            'timestamp': forecast_timestamps,
            'horizon': list(range(1, self.forecast_horizon + 1)),
            'y_hat': predictions
        })
        
        self.logger.info(f"Generated forecasts for {len(forecast_df)} timepoints using global direct model")
        
        return ForecastResults(
            forecast_df=forecast_df,
            latest_demand=latest_demand,
            latest_weather=latest_weather,
            forecast_start=forecast_start,
            forecast_end=forecast_timestamps[-1],
            model_path="global_direct_model",
            model_version=model_metadata.get('training_date', 'unknown')
        )
    
    def _evaluate_performance(self, model: Any, raw_data: Dict[str, pd.DataFrame]) -> EvaluationResults:
        """Evaluate model performance on the evaluation window using the global direct model."""
        self.logger.info("Evaluating model performance using global direct model...")
        
        # Prepare evaluation data
        eval_demand, eval_weather = prepare_evaluation_data(
            raw_data['demand'], raw_data['weather'], self.evaluation_window
        )
        
        # Create features for evaluation using the unified feature builder
        # Use all issue times in the evaluation window and all horizons
        issue_times = eval_demand['timestamp']
        horizons = list(range(1, self.forecast_horizon + 1))
        
        # Create features for evaluation using the vectorized approach
        eval_features = self.feature_engineer.create_features_unified_vectorized(
            eval_demand, 
            eval_weather,
            issue_times=issue_times,
            horizons=horizons
        )
        
        # Remove timestamp columns and target before making predictions
        feature_cols = [col for col in eval_features.columns 
                       if col not in ['issue_timestamp', 'target_timestamp', 'target_demand_mw']]
        
        eval_features_for_prediction = eval_features[feature_cols]
        
        # Make predictions using the global model
        predictions = model.predict(eval_features_for_prediction)
        
        # Calculate metrics
        actual_values = eval_features['target_demand_mw'].values
        predicted_values = predictions
        horizon_values = eval_features['horizon'].values
        
        # Evaluate performance
        overall_metrics, horizon_metrics = evaluate_model_performance(
            predicted_values, actual_values, horizon_values, self.evaluation_metrics
        )
        
        # Calculate baseline metrics
        baseline_metrics = calculate_baseline_metrics(eval_demand, self.forecast_horizon)
        
        # Create residuals dataframe
        residuals_df = create_residuals_dataframe(
            eval_features['target_timestamp'],
            eval_features['horizon'],
            actual_values,
            predicted_values,
            eval_features
        )
        
        # Get evaluation period info
        latest_timestamp = raw_data['demand']['timestamp'].max()
        evaluation_start = latest_timestamp - timedelta(hours=self.evaluation_window)
        
        return EvaluationResults(
            overall_metrics=overall_metrics,
            horizon_metrics=horizon_metrics,
            baseline_metrics=baseline_metrics,
            residuals_df=residuals_df,
            evaluation_start=evaluation_start,
            evaluation_end=latest_timestamp,
            evaluation_samples=len(residuals_df)
        )
    
    def _save_results(self, forecast_results: ForecastResults, 
                     evaluation_results: EvaluationResults, 
                     model_metadata: Dict[str, Any]) -> Dict[str, str]:
        """Save all results to files in the run directory."""
        saved_files = {}
        
        # Save forecast results
        forecast_path = self.run_dir / "forecast.parquet"
        forecast_results.forecast_df.to_parquet(forecast_path, index=False)
        saved_files['forecast'] = str(forecast_path)
        
        # Save progress log
        progress_data = {
            'run_id': self.run_id,
            'model_type': 'Global Direct (Issue-Time Lags)',
            'timestamp': datetime.now().isoformat(),
            'status': 'completed',
            'steps': [
                {'step': 'load_model', 'status': 'completed', 'timestamp': datetime.now().isoformat()},
                {'step': 'load_data', 'status': 'completed', 'timestamp': datetime.now().isoformat()},
                {'step': 'generate_forecasts', 'status': 'completed', 'timestamp': datetime.now().isoformat()},
                {'step': 'evaluate_performance', 'status': 'completed', 'timestamp': datetime.now().isoformat()},
                {'step': 'save_results', 'status': 'completed', 'timestamp': datetime.now().isoformat()}
            ]
        }
        progress_path = self.run_dir / "progress.json"
        save_json_artifact(progress_data, progress_path, self.logger)
        saved_files['progress'] = str(progress_path)
        
        # Save scoring summary
        scoring_summary = {
            'run_id': self.run_id,
            'model_type': 'Global Direct (Issue-Time Lags)',
            'model_id': model_metadata.get('model_path', 'unknown'),
            'model_version': model_metadata.get('training_date', 'unknown'),
            'as_of_timestamp': self.as_of.isoformat(),
            'last_demand_timestamp': forecast_results.latest_demand.isoformat(),
            'last_weather_timestamp': forecast_results.latest_weather.isoformat(),
            'forecast_file_path': str(forecast_path),
            'forecast_start': forecast_results.forecast_start.isoformat(),
            'forecast_end': forecast_results.forecast_end.isoformat()
        }
        summary_path = self.run_dir / "scoring_summary.json"
        save_json_artifact(scoring_summary, summary_path, self.logger)
        saved_files['summary'] = str(summary_path)
        
        # Save metrics with improvements
        improvement_metrics = calculate_improvement_metrics(
            evaluation_results.overall_metrics, evaluation_results.baseline_metrics
        )
        
        metrics_latest = {
            'model_type': 'Global Direct (Issue-Time Lags)',
            'overall_metrics': evaluation_results.overall_metrics,
            'baseline_metrics': evaluation_results.baseline_metrics,
            'improvement_metrics': improvement_metrics,
            'evaluation_period': {
                'start': evaluation_results.evaluation_start.isoformat(),
                'end': evaluation_results.evaluation_end.isoformat(),
                'samples': evaluation_results.evaluation_samples
            }
        }
        
        metrics_path = self.run_dir / "metrics.json"
        save_json_artifact(metrics_latest, metrics_path, self.logger)
        saved_files['metrics'] = str(metrics_path)
        
        # Save horizon metrics
        horizon_metrics_df = pd.DataFrame([
            {'horizon': horizon, **metrics}
            for horizon, metrics in evaluation_results.horizon_metrics.items()
        ])
        horizon_metrics_path = self.run_dir / "metrics_by_horizon.csv"
        horizon_metrics_df.to_csv(horizon_metrics_path, index=False)
        saved_files['horizon_metrics'] = str(horizon_metrics_path)
        
        # Save residuals
        residuals_path = self.run_dir / "residuals.parquet"
        evaluation_results.residuals_df.to_parquet(residuals_path, index=False)
        saved_files['residuals'] = str(residuals_path)
        
        # Save baseline metrics
        baseline_path = self.run_dir / "baseline_metrics.json"
        save_json_artifact(evaluation_results.baseline_metrics, baseline_path, self.logger)
        saved_files['baseline'] = str(baseline_path)
        
        self.logger.info(f"Saved results with run ID: {self.run_id}")
        return saved_files
