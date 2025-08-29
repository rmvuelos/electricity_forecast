"""
Scoring Engine

Main orchestration engine for scoring and evaluation operations.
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
from .artifacts import ScoringArtifacts, EvaluationResults, ForecastResults
from .features import ScoringFeatureEngineer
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


class ScoringEngine:
    """Main engine for generating forecasts and evaluating model performance."""
    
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
        
        # Initialize components
        self.feature_engineer = ScoringFeatureEngineer(self.logger)
        
        # Create run-specific directories
        self.run_id = f"scoring_{datetime.now().strftime('%Y%m%d_%H%M')}"
        self.run_dir = create_run_directory(Path(config.scoring_reports_out), self.run_id)
        
        # Setup paths
        self.models_dir = Path(config.scoring_models_in)
        self.data_dir = Path(config.data_dir)
        
        self.logger.info(f"Initialized ScoringEngine with run ID: {self.run_id}")
    
    def run_scoring(self) -> ScoringArtifacts:
        """
        Main method to run scoring and evaluation.
        
        Returns:
            ScoringArtifacts with all results and metadata
        """
        self.logger.info("Starting Module 6 - Scoring & Evaluation")
        
        try:
            # Load latest models
            models, model_metadata = self._load_latest_model()
            
            # Load and prepare data
            raw_data = self._load_raw_data()
            
            # Generate forecasts
            forecast_results = self._generate_forecasts(models, raw_data, model_metadata)
            
            # Evaluate performance
            evaluation_results = self._evaluate_performance(models, raw_data)
            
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
            
            self.logger.info("Scoring and evaluation completed successfully!")
            return artifacts
            
        except Exception as e:
            self.logger.error(f"Scoring failed: {e}")
            raise
    
    def _load_latest_model(self) -> Tuple[Dict[int, Any], Dict[str, Any]]:
        """Load the most recent trained models (per-horizon and global)."""
        # Load metadata first to get model paths
        metadata_file = self.models_dir / "model_metadata.json"
        if not metadata_file.exists():
            raise FileNotFoundError(f"Model metadata not found at {metadata_file}")
        
        model_metadata = load_json_artifact(metadata_file, self.logger)
        
        # Load global model for forecasting and horizon models for evaluation
        models = {}
        global_model = None
        model_paths = model_metadata.get('model_paths', {})
        
        for horizon_str, model_path in model_paths.items():
            horizon = int(horizon_str) if horizon_str != 'global' else 'global'
            model_file = Path(model_path)
            
            if not model_file.exists():
                self.logger.warning(f"Model file not found: {model_file}")
                continue
            
            with open(model_file, 'rb') as f:
                if horizon_str == 'global':
                    global_model = pickle.load(f)
                    self.logger.info(f"Loaded global model: {model_file}")
                else:
                    models[horizon] = pickle.load(f)
                    self.logger.info(f"Loaded model for horizon {horizon}: {model_file}")
        
        if global_model is None:
            raise FileNotFoundError(f"Global model not found in {self.models_dir}")
        
        self.logger.info(f"Loaded global model and {len(models)} horizon models")
        return {'global': global_model, 'horizons': models}, model_metadata
    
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
    
    def _generate_forecasts(self, models: Dict[str, Any], raw_data: Dict[str, pd.DataFrame], 
                          model_metadata: Dict[str, Any]) -> ForecastResults:
        """Generate forecasts using per-horizon models."""
        self.logger.info("Generating forecasts using per-horizon models...")
        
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
        
        # Create vectorized features
        forecast_features = self.feature_engineer.create_forecast_features_vectorized(
            raw_data, self.forecast_horizon
        )
        
        # Remove timestamp column before making predictions
        forecast_features_for_prediction = forecast_features.drop('timestamp', axis=1, errors='ignore')
        
        # Make predictions using per-horizon models
        predictions = []
        horizon_models = models['horizons']
        available_horizons = sorted(horizon_models.keys())
        
        for i, horizon in enumerate(range(1, self.forecast_horizon + 1)):
            # Find the closest available horizon model
            closest_horizon = min(available_horizons, key=lambda x: abs(x - horizon))
            model = horizon_models[closest_horizon]
            
            # Get the feature row for this horizon
            horizon_features = forecast_features_for_prediction.iloc[i:i+1]
            
            # Make prediction
            prediction = model.predict(horizon_features)[0]
            predictions.append(prediction)
            
            self.logger.debug(f"Horizon {horizon}: using model h{closest_horizon:02d}, prediction: {prediction:.2f}")
        
        # Create forecast results
        forecast_df = pd.DataFrame({
            'timestamp': forecast_timestamps,
            'horizon': range(1, self.forecast_horizon + 1),
            'y_hat': predictions
        })
        
        self.logger.info(f"Generated forecasts for {len(forecast_df)} timepoints using {len(horizon_models)} horizon models")
        
        return ForecastResults(
            forecast_df=forecast_df,
            latest_demand=latest_demand,
            latest_weather=latest_weather,
            forecast_start=forecast_start,
            forecast_end=forecast_timestamps[-1],
            model_path=f"per_horizon_models_{len(horizon_models)}_models",
            model_version=model_metadata.get('training_date', 'unknown')
        )
    
    def _evaluate_performance(self, models: Dict[str, Any], raw_data: Dict[str, pd.DataFrame]) -> EvaluationResults:
        """Evaluate model performance on the evaluation window using per-horizon models."""
        self.logger.info("Evaluating model performance using per-horizon models...")
        
        # Prepare evaluation data
        eval_demand, eval_weather = prepare_evaluation_data(
            raw_data['demand'], raw_data['weather'], self.evaluation_window
        )
        
        # Create evaluation features
        eval_features = self.feature_engineer.create_evaluation_features(
            eval_demand, eval_weather, self.forecast_horizon
        )
        
        # Remove timestamp and target columns before making predictions
        eval_features_for_prediction = eval_features.drop(['timestamp', 'demand_mw'], axis=1, errors='ignore')
        
        # Make predictions for evaluation period using per-horizon models
        predictions = []
        horizon_models = models['horizons']
        available_horizons = sorted(horizon_models.keys())
        
        for i, row in eval_features_for_prediction.iterrows():
            horizon = eval_features.iloc[i]['horizon']
            # Find the closest available horizon model
            closest_horizon = min(available_horizons, key=lambda x: abs(x - horizon))
            model = horizon_models[closest_horizon]
            
            # Get the feature row for this prediction
            horizon_features = eval_features_for_prediction.iloc[i:i+1]
            
            # Make prediction
            prediction = model.predict(horizon_features)[0]
            predictions.append(prediction)
        
        # Calculate metrics
        actual_values = eval_features['demand_mw'].values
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
            eval_features['timestamp'],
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
