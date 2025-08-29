"""
Scoring & Evaluation Module

Generates 72-hour forecasts using the trained model and evaluates performance
on the last 144 hours. This is the production-facing step of the pipeline.
"""

import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime, timedelta
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import config
from .feature_engineering import FeatureEngineer


class ScoringEngine:
    """Generates forecasts and evaluates model performance."""
    
    def __init__(self):
        self.models_dir = Path(config.scoring_models_in)
        self.features_dir = Path(config.scoring_features_in)
        self.forecasts_dir = Path(config.scoring_forecasts_out)
        self.reports_dir = Path(config.scoring_reports_out)
        
        # Create output directories
        self.forecasts_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        logging.basicConfig(level=getattr(logging, config.log_level))
        self.logger = logging.getLogger(__name__)
        
        # Initialize feature engineer
        self.feature_engineer = FeatureEngineer()
        
        # Scoring configuration
        self.forecast_horizon = config.scoring_forecast_horizon
        self.evaluation_window = config.scoring_evaluation_window
        self.evaluation_metrics = config.scoring_evaluation_metrics
        
        # Determine as-of timestamp
        if config.scoring_as_of:
            self.as_of = pd.to_datetime(config.scoring_as_of)
        else:
            self.as_of = pd.Timestamp.now()
    
    def run_scoring(self) -> Dict[str, Any]:
        """
        Main method to run scoring and evaluation.
        
        Returns:
            Dictionary with scoring results and metadata
        """
        self.logger.info("Starting Module 6 - Scoring & Evaluation")
        
        # Load latest model
        model, model_metadata = self._load_latest_model()
        
        # Load and prepare data
        raw_data = self._load_raw_data()
        
        # Generate forecasts
        forecast_results = self._generate_forecasts(model, raw_data)
        
        # Evaluate performance
        evaluation_results = self._evaluate_performance(model, raw_data, forecast_results)
        
        # Save results
        saved_files = self._save_results(forecast_results, evaluation_results, model_metadata)
        
        # Generate HTML report
        self._generate_html_report(forecast_results, evaluation_results, model_metadata)
        
        # Print summary
        self._print_summary(forecast_results, evaluation_results, model_metadata)
        
        return {
            'forecast_results': forecast_results,
            'evaluation_results': evaluation_results,
            'model_metadata': model_metadata,
            'saved_files': saved_files
        }
    
    def _load_latest_model(self) -> Tuple[Any, Dict[str, Any]]:
        """Load the most recent trained model."""
        # Find latest model file
        model_files = list(self.models_dir.glob("model_lgbm_global_*.pkl"))
        if not model_files:
            raise FileNotFoundError(f"No model files found in {self.models_dir}")
        
        latest_model_file = max(model_files, key=lambda x: x.stat().st_mtime)
        
        # Load model
        with open(latest_model_file, 'rb') as f:
            model = pickle.load(f)
        
        # Load metadata
        metadata_file = self.models_dir / "model_metadata.json"
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                model_metadata = json.load(f)
        else:
            model_metadata = {'model_path': str(latest_model_file)}
        
        self.logger.info(f"Loaded model: {latest_model_file}")
        return model, model_metadata
    
    def _load_raw_data(self) -> Dict[str, pd.DataFrame]:
        """Load raw demand and weather data."""
        # Load demand data
        demand_path = Path(config.data_dir) / "ree.parquet"
        if not demand_path.exists():
            raise FileNotFoundError(f"Demand data not found at {demand_path}")
        
        demand_df = pd.read_parquet(demand_path)
        demand_df['timestamp'] = pd.to_datetime(demand_df['timestamp'])
        
        # Load weather data
        weather_path = Path(config.data_dir) / "weather.parquet"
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
    
    def _generate_forecasts(self, model: Any, raw_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Generate 72-hour forecasts."""
        self.logger.info("Generating forecasts...")
        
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
        
        # Create forecast features
        forecast_features = []
        for i, timestamp in enumerate(forecast_timestamps):
            horizon = i + 1
            
            # Create features for this forecast point
            features = self._create_forecast_features(
                raw_data, timestamp, horizon
            )
            forecast_features.append(features)
        
        forecast_df = pd.concat(forecast_features, ignore_index=True)
        
        # Remove timestamp column before making predictions
        forecast_features_for_prediction = forecast_df.drop('timestamp', axis=1, errors='ignore')
        
        # Make predictions
        predictions = model.predict(forecast_features_for_prediction)
        
        # Create forecast results
        forecast_results = pd.DataFrame({
            'timestamp': forecast_timestamps,
            'horizon': range(1, self.forecast_horizon + 1),
            'y_hat': predictions
        })
        
        self.logger.info(f"Generated forecasts for {len(forecast_results)} timepoints")
        
        return {
            'forecast_df': forecast_results,
            'latest_demand': latest_demand,
            'latest_weather': latest_weather,
            'forecast_start': forecast_start,
            'forecast_end': forecast_timestamps[-1]
        }
    
    def _create_forecast_features(self, raw_data: Dict[str, pd.DataFrame], 
                                timestamp: pd.Timestamp, horizon: int) -> pd.DataFrame:
        """Create features for a specific forecast timestamp."""
        # Get latest values for lag features
        latest_demand = raw_data['demand']['demand_mw'].iloc[-1]
        latest_temp = raw_data['weather']['temperature_celsius'].iloc[-1]
        latest_humidity = raw_data['weather']['humidity_percent'].iloc[-1]
        latest_wind_speed = raw_data['weather']['wind_speed_kmh'].iloc[-1]
        latest_wind_direction = raw_data['weather']['wind_direction_degrees'].iloc[-1]
        
        # Create all features that match the training model
        forecast_features = pd.DataFrame({
            'timestamp': [timestamp],
            'temperature_celsius': [latest_temp],
            'humidity_percent': [latest_humidity],
            'precipitation_mm': [0],  # Default value
            'wind_speed_kmh': [latest_wind_speed],
            'wind_direction_degrees': [latest_wind_direction],
            'calendar_day_of_week': [timestamp.dayofweek],
            'calendar_is_weekend': [1 if timestamp.dayofweek in [5, 6] else 0],
            'calendar_hour': [timestamp.hour],
            'calendar_is_peak': [1 if 8 <= timestamp.hour <= 20 else 0],
            'fourier_daily_sin24_k1': [np.sin(2 * np.pi * 1 * timestamp.hour / 24)],
            'fourier_daily_cos24_k1': [np.cos(2 * np.pi * 1 * timestamp.hour / 24)],
            'fourier_daily_sin24_k2': [np.sin(2 * np.pi * 2 * timestamp.hour / 24)],
            'fourier_daily_cos24_k2': [np.cos(2 * np.pi * 2 * timestamp.hour / 24)],
            'fourier_daily_sin24_k3': [np.sin(2 * np.pi * 3 * timestamp.hour / 24)],
            'fourier_daily_cos24_k3': [np.cos(2 * np.pi * 3 * timestamp.hour / 24)],
            'fourier_weekly_sin168_k1': [np.sin(2 * np.pi * 1 * (timestamp.dayofweek * 24 + timestamp.hour) / 168)],
            'fourier_weekly_cos168_k1': [np.cos(2 * np.pi * 1 * (timestamp.dayofweek * 24 + timestamp.hour) / 168)],
            'fourier_daily_x_peak_sin24_k1': [np.sin(2 * np.pi * 1 * timestamp.hour / 24) * (1 if 8 <= timestamp.hour <= 20 else 0)],
            'fourier_daily_x_peak_cos24_k1': [np.cos(2 * np.pi * 1 * timestamp.hour / 24) * (1 if 8 <= timestamp.hour <= 20 else 0)],
            'fourier_daily_x_peak_sin24_k2': [np.sin(2 * np.pi * 2 * timestamp.hour / 24) * (1 if 8 <= timestamp.hour <= 20 else 0)],
            'fourier_daily_x_peak_cos24_k2': [np.cos(2 * np.pi * 2 * timestamp.hour / 24) * (1 if 8 <= timestamp.hour <= 20 else 0)],
            'fourier_daily_x_peak_sin24_k3': [np.sin(2 * np.pi * 3 * timestamp.hour / 24) * (1 if 8 <= timestamp.hour <= 20 else 0)],
            'fourier_daily_x_peak_cos24_k3': [np.cos(2 * np.pi * 3 * timestamp.hour / 24) * (1 if 8 <= timestamp.hour <= 20 else 0)],
            'demand_lag_short_1h': [latest_demand],
            'demand_lag_short_3h': [latest_demand],
            'demand_lag_short_6h': [latest_demand],
            'demand_lag_short_12h': [latest_demand],
            'demand_lag_daily_24h': [latest_demand],
            'demand_lag_daily_48h': [latest_demand],
            'demand_roll_24h_mean': [latest_demand],
            'demand_roll_24h_std': [0],  # Simplified
            'weather_now_temp': [latest_temp],
            'weather_now_humidity': [latest_humidity],
            'weather_now_wind_speed': [latest_wind_speed],
            'weather_lag_temp_3h': [latest_temp],
            'weather_lag_temp_24h': [latest_temp],
            'weather_lag_humidity_3h': [latest_humidity],
            'weather_lag_wind_speed_20h': [latest_wind_speed],
            'weather_thresholds_temp_above_30': [1 if latest_temp > 30 else 0],
            'interactions_temp_x_humidity': [latest_temp * latest_humidity],
            'horizon': [horizon]
        })
        
        return forecast_features
    
    def _evaluate_performance(self, model: Any, raw_data: Dict[str, pd.DataFrame], 
                            forecast_results: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate model performance on the last 144 hours."""
        self.logger.info("Evaluating model performance...")
        
        # Get evaluation period
        latest_timestamp = raw_data['demand']['timestamp'].max()
        evaluation_start = latest_timestamp - timedelta(hours=self.evaluation_window)
        
        # Filter data for evaluation period
        eval_demand = raw_data['demand'][
            raw_data['demand']['timestamp'] >= evaluation_start
        ].copy()
        eval_weather = raw_data['weather'][
            raw_data['weather']['timestamp'] >= evaluation_start
        ].copy()
        
        # Create evaluation features
        eval_features = self._create_evaluation_features(eval_demand, eval_weather)
        
        # Remove timestamp and target columns before making predictions
        eval_features_for_prediction = eval_features.drop(['timestamp', 'demand_mw'], axis=1, errors='ignore')
        
        # Make predictions for evaluation period
        eval_predictions = model.predict(eval_features_for_prediction)
        
        # Calculate metrics
        actual_values = eval_features['demand_mw'].values
        predicted_values = eval_predictions
        
        # Overall metrics
        overall_metrics = {}
        if 'mae' in self.evaluation_metrics:
            overall_metrics['mae'] = mean_absolute_error(actual_values, predicted_values)
        if 'rmse' in self.evaluation_metrics:
            overall_metrics['rmse'] = np.sqrt(mean_squared_error(actual_values, predicted_values))
        
        # Metrics by horizon
        horizon_metrics = {}
        for horizon in eval_features['horizon'].unique():
            horizon_mask = eval_features['horizon'] == horizon
            y_true_horizon = actual_values[horizon_mask]
            y_pred_horizon = predicted_values[horizon_mask]
            
            horizon_metrics[horizon] = {}
            if 'mae' in self.evaluation_metrics:
                horizon_metrics[horizon]['mae'] = mean_absolute_error(y_true_horizon, y_pred_horizon)
            if 'rmse' in self.evaluation_metrics:
                horizon_metrics[horizon]['rmse'] = np.sqrt(mean_squared_error(y_true_horizon, y_pred_horizon))
        
        # Calculate baseline metrics
        baseline_metrics = self._calculate_baseline_metrics(eval_demand)
        
        # Create residuals dataframe
        residuals_df = pd.DataFrame({
            'timestamp': eval_features['timestamp'],
            'horizon': eval_features['horizon'],
            'y_true': actual_values,
            'y_hat': predicted_values,
            'residual': actual_values - predicted_values,
            'abs_error': np.abs(actual_values - predicted_values),
            'squared_error': (actual_values - predicted_values) ** 2
        })
        
        # Add context features
        if 'temperature_celsius' in eval_features.columns:
            residuals_df['temperature_celsius'] = eval_features['temperature_celsius']
        if 'humidity_percent' in eval_features.columns:
            residuals_df['humidity_percent'] = eval_features['humidity_percent']
        
        return {
            'overall_metrics': overall_metrics,
            'horizon_metrics': horizon_metrics,
            'baseline_metrics': baseline_metrics,
            'residuals_df': residuals_df,
            'evaluation_start': evaluation_start,
            'evaluation_end': latest_timestamp,
            'evaluation_samples': len(residuals_df)
        }
    
    def _create_evaluation_features(self, demand_df: pd.DataFrame, 
                                  weather_df: pd.DataFrame) -> pd.DataFrame:
        """Create features for evaluation period."""
        # Merge demand and weather data
        merged_data = pd.merge(demand_df, weather_df, on='timestamp', how='left')
        
        # Create features manually for evaluation
        features = self._create_features_for_data(merged_data)
        
        # Create horizon-expanded dataset
        horizons = range(1, self.forecast_horizon + 1)
        expanded_features = []
        
        for horizon in horizons:
            # Shift target by horizon
            y_horizon = features['demand_mw'].shift(-horizon)
            
            # Create features for this horizon
            X_horizon = features.copy()
            X_horizon['horizon'] = horizon
            
            # Remove rows where we don't have future target values
            valid_mask = ~y_horizon.isna()
            X_horizon = X_horizon[valid_mask]
            y_horizon = y_horizon[valid_mask]
            
            # Add target back for evaluation
            X_horizon['demand_mw'] = y_horizon
            
            expanded_features.append(X_horizon)
        
        return pd.concat(expanded_features, ignore_index=True)
    
    def _create_features_for_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create features for a given dataset."""
        features = df.copy()
        
        # Add missing columns if they don't exist
        if 'precipitation_mm' not in features.columns:
            features['precipitation_mm'] = 0
        
        # Add calendar features
        features['calendar_day_of_week'] = features['timestamp'].dt.dayofweek
        features['calendar_is_weekend'] = features['calendar_day_of_week'].isin([5, 6]).astype(int)
        features['calendar_hour'] = features['timestamp'].dt.hour
        features['calendar_is_peak'] = features['calendar_hour'].between(8, 20).astype(int)
        
        # Add Fourier features (exact names from training)
        features['fourier_daily_sin24_k1'] = np.sin(2 * np.pi * 1 * features['calendar_hour'] / 24)
        features['fourier_daily_cos24_k1'] = np.cos(2 * np.pi * 1 * features['calendar_hour'] / 24)
        features['fourier_daily_sin24_k2'] = np.sin(2 * np.pi * 2 * features['calendar_hour'] / 24)
        features['fourier_daily_cos24_k2'] = np.cos(2 * np.pi * 2 * features['calendar_hour'] / 24)
        features['fourier_daily_sin24_k3'] = np.sin(2 * np.pi * 3 * features['calendar_hour'] / 24)
        features['fourier_daily_cos24_k3'] = np.cos(2 * np.pi * 3 * features['calendar_hour'] / 24)
        
        hour_of_week = features['calendar_day_of_week'] * 24 + features['calendar_hour']
        features['fourier_weekly_sin168_k1'] = np.sin(2 * np.pi * 1 * hour_of_week / 168)
        features['fourier_weekly_cos168_k1'] = np.cos(2 * np.pi * 1 * hour_of_week / 168)
        
        # Add Fourier x peak interaction features
        features['fourier_daily_x_peak_sin24_k1'] = features['fourier_daily_sin24_k1'] * features['calendar_is_peak']
        features['fourier_daily_x_peak_cos24_k1'] = features['fourier_daily_cos24_k1'] * features['calendar_is_peak']
        features['fourier_daily_x_peak_sin24_k2'] = features['fourier_daily_sin24_k2'] * features['calendar_is_peak']
        features['fourier_daily_x_peak_cos24_k2'] = features['fourier_daily_cos24_k2'] * features['calendar_is_peak']
        features['fourier_daily_x_peak_sin24_k3'] = features['fourier_daily_sin24_k3'] * features['calendar_is_peak']
        features['fourier_daily_x_peak_cos24_k3'] = features['fourier_daily_cos24_k3'] * features['calendar_is_peak']
        
        # Add demand lag features (exact names from training)
        features['demand_lag_short_1h'] = features['demand_mw'].shift(1)
        features['demand_lag_short_3h'] = features['demand_mw'].shift(3)
        features['demand_lag_short_6h'] = features['demand_mw'].shift(6)
        features['demand_lag_short_12h'] = features['demand_mw'].shift(12)
        features['demand_lag_daily_24h'] = features['demand_mw'].shift(24)
        features['demand_lag_daily_48h'] = features['demand_mw'].shift(48)
        
        # Add rolling features
        features['demand_roll_24h_mean'] = features['demand_mw'].rolling(24).mean()
        features['demand_roll_24h_std'] = features['demand_mw'].rolling(24).std()
        
        # Add weather features (exact names from training)
        features['weather_now_temp'] = features['temperature_celsius']
        features['weather_now_humidity'] = features['humidity_percent']
        features['weather_now_wind_speed'] = features['wind_speed_kmh']
        
        features['weather_lag_temp_3h'] = features['temperature_celsius'].shift(3)
        features['weather_lag_temp_24h'] = features['temperature_celsius'].shift(24)
        features['weather_lag_humidity_3h'] = features['humidity_percent'].shift(3)
        features['weather_lag_wind_speed_20h'] = features['wind_speed_kmh'].shift(20)
        
        features['weather_thresholds_temp_above_30'] = (features['temperature_celsius'] > 30).astype(int)
        features['interactions_temp_x_humidity'] = features['temperature_celsius'] * features['humidity_percent']
        
        return features
    
    def _calculate_baseline_metrics(self, demand_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate baseline metrics (naive and seasonal-naive)."""
        # Sort by timestamp
        demand_df = demand_df.sort_values('timestamp').reset_index(drop=True)
        
        # Naive baseline: use current value as prediction
        naive_errors = []
        seasonal_naive_errors = []
        
        for i in range(1, min(self.forecast_horizon + 1, len(demand_df))):
            if i < len(demand_df):
                actual = demand_df.iloc[i]['demand_mw']
                
                # Naive: current value
                naive_pred = demand_df.iloc[i-1]['demand_mw']
                naive_errors.append(abs(actual - naive_pred))
                
                # Seasonal naive: same hour yesterday (24h ago)
                if i >= 24:
                    seasonal_pred = demand_df.iloc[i-24]['demand_mw']
                    seasonal_naive_errors.append(abs(actual - seasonal_pred))
        
        baseline_metrics = {
            'naive_mae': np.mean(naive_errors) if naive_errors else np.nan,
            'seasonal_naive_mae': np.mean(seasonal_naive_errors) if seasonal_naive_errors else np.nan
        }
        
        return baseline_metrics
    
    def _save_results(self, forecast_results: Dict[str, Any], 
                     evaluation_results: Dict[str, Any], 
                     model_metadata: Dict[str, Any]) -> Dict[str, str]:
        """Save all results to files."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        run_id = f"scoring_{timestamp}"
        
        saved_files = {}
        
        # Save forecast results
        forecast_path = self.forecasts_dir / f"forecast_{timestamp}.parquet"
        forecast_results['forecast_df'].to_parquet(forecast_path, index=False)
        saved_files['forecast'] = str(forecast_path)
        
        # Save progress log
        progress_data = {
            'run_id': run_id,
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
        progress_path = self.forecasts_dir / f"progress_{timestamp}.json"
        with open(progress_path, 'w') as f:
            json.dump(progress_data, f, indent=2)
        saved_files['progress'] = str(progress_path)
        
        # Save scoring summary
        scoring_summary = {
            'run_id': run_id,
            'model_id': model_metadata.get('model_path', 'unknown'),
            'model_version': model_metadata.get('training_date', 'unknown'),
            'as_of_timestamp': self.as_of.isoformat(),
            'last_demand_timestamp': forecast_results['latest_demand'].isoformat(),
            'last_weather_timestamp': forecast_results['latest_weather'].isoformat(),
            'forecast_file_path': str(forecast_path),
            'forecast_start': forecast_results['forecast_start'].isoformat(),
            'forecast_end': forecast_results['forecast_end'].isoformat()
        }
        summary_path = self.reports_dir / "scoring_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(scoring_summary, f, indent=2)
        saved_files['summary'] = str(summary_path)
        
        # Save metrics
        metrics_latest = {
            'overall_metrics': evaluation_results['overall_metrics'],
            'baseline_metrics': evaluation_results['baseline_metrics'],
            'improvement_vs_naive': None,  # Will be calculated
            'improvement_vs_seasonal_naive': None,  # Will be calculated
            'evaluation_period': {
                'start': evaluation_results['evaluation_start'].isoformat(),
                'end': evaluation_results['evaluation_end'].isoformat(),
                'samples': evaluation_results['evaluation_samples']
            }
        }
        
        # Calculate improvements
        if 'mae' in evaluation_results['overall_metrics']:
            model_mae = evaluation_results['overall_metrics']['mae']
            naive_mae = evaluation_results['baseline_metrics']['naive_mae']
            seasonal_naive_mae = evaluation_results['baseline_metrics']['seasonal_naive_mae']
            
            if not np.isnan(naive_mae):
                metrics_latest['improvement_vs_naive'] = (naive_mae - model_mae) / naive_mae * 100
            if not np.isnan(seasonal_naive_mae):
                metrics_latest['improvement_vs_seasonal_naive'] = (seasonal_naive_mae - model_mae) / seasonal_naive_mae * 100
        
        metrics_path = self.reports_dir / "metrics_latest.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics_latest, f, indent=2)
        saved_files['metrics'] = str(metrics_path)
        
        # Save horizon metrics
        horizon_metrics_df = pd.DataFrame([
            {'horizon': horizon, **metrics}
            for horizon, metrics in evaluation_results['horizon_metrics'].items()
        ])
        horizon_metrics_path = self.reports_dir / "metrics_by_horizon.csv"
        horizon_metrics_df.to_csv(horizon_metrics_path, index=False)
        saved_files['horizon_metrics'] = str(horizon_metrics_path)
        
        # Save residuals
        residuals_path = self.reports_dir / "residuals_latest.parquet"
        evaluation_results['residuals_df'].to_parquet(residuals_path, index=False)
        saved_files['residuals'] = str(residuals_path)
        
        # Save baseline metrics
        baseline_path = self.reports_dir / "baseline_metrics.json"
        with open(baseline_path, 'w') as f:
            json.dump(evaluation_results['baseline_metrics'], f, indent=2)
        saved_files['baseline'] = str(baseline_path)
        
        self.logger.info(f"Saved results with run ID: {run_id}")
        return saved_files
    
    def _generate_html_report(self, forecast_results: Dict[str, Any], 
                            evaluation_results: Dict[str, Any], 
                            model_metadata: Dict[str, Any]):
        """Generate HTML report with visualizations."""
        self.logger.info("Generating HTML report...")
        
        # Create plots
        self._create_forecast_plots(forecast_results, evaluation_results)
        
        # Generate HTML content
        html_content = self._create_html_content(forecast_results, evaluation_results, model_metadata)
        
        # Save HTML report
        report_path = self.reports_dir / "scoring_evaluation.html"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        self.logger.info(f"HTML report saved to: {report_path}")
    
    def _create_forecast_plots(self, forecast_results: Dict[str, Any], 
                             evaluation_results: Dict[str, Any]):
        """Create plots for the HTML report."""
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Scoring & Evaluation Results', fontsize=16, fontweight='bold')
        
        # Plot 1: Forecast vs Actual (evaluation period)
        ax1 = axes[0, 0]
        residuals_df = evaluation_results['residuals_df']
        
        # Group by timestamp and calculate mean predictions
        eval_forecast = residuals_df.groupby('timestamp').agg({
            'y_true': 'mean',
            'y_hat': 'mean'
        }).reset_index()
        
        ax1.plot(eval_forecast['timestamp'], eval_forecast['y_true'], 
                label='Actual', linewidth=2, alpha=0.8)
        ax1.plot(eval_forecast['timestamp'], eval_forecast['y_hat'], 
                label='Predicted', linewidth=2, alpha=0.8)
        ax1.set_title('Forecast vs Actual (Evaluation Period)')
        ax1.set_xlabel('Timestamp')
        ax1.set_ylabel('Demand (MW)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Error by Horizon
        ax2 = axes[0, 1]
        horizon_metrics = evaluation_results['horizon_metrics']
        horizons = list(horizon_metrics.keys())
        mae_values = [horizon_metrics[h]['mae'] for h in horizons]
        
        ax2.bar(horizons, mae_values, alpha=0.7, color='skyblue')
        ax2.set_title('MAE by Horizon')
        ax2.set_xlabel('Horizon (hours)')
        ax2.set_ylabel('MAE (MW)')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Residuals Distribution
        ax3 = axes[1, 0]
        residuals = evaluation_results['residuals_df']['residual']
        ax3.hist(residuals, bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
        ax3.set_title('Residuals Distribution')
        ax3.set_xlabel('Residual (MW)')
        ax3.set_ylabel('Frequency')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Residuals vs Predicted
        ax4 = axes[1, 1]
        ax4.scatter(evaluation_results['residuals_df']['y_hat'], 
                   evaluation_results['residuals_df']['residual'], 
                   alpha=0.6, s=20)
        ax4.axhline(y=0, color='red', linestyle='--', alpha=0.8)
        ax4.set_title('Residuals vs Predicted')
        ax4.set_xlabel('Predicted Demand (MW)')
        ax4.set_ylabel('Residual (MW)')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.reports_dir / "scoring_plots.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_html_content(self, forecast_results: Dict[str, Any], 
                           evaluation_results: Dict[str, Any], 
                           model_metadata: Dict[str, Any]) -> str:
        """Create HTML content for the report."""
        overall_metrics = evaluation_results['overall_metrics']
        baseline_metrics = evaluation_results['baseline_metrics']
        
        # Calculate improvements
        improvement_vs_naive = None
        improvement_vs_seasonal = None
        
        if 'mae' in overall_metrics:
            model_mae = overall_metrics['mae']
            naive_mae = baseline_metrics['naive_mae']
            seasonal_naive_mae = baseline_metrics['seasonal_naive_mae']
            
            if not np.isnan(naive_mae):
                improvement_vs_naive = (naive_mae - model_mae) / naive_mae * 100
            if not np.isnan(seasonal_naive_mae):
                improvement_vs_seasonal = (seasonal_naive_mae - model_mae) / seasonal_naive_mae * 100
        
        # Format metric values
        mae_value = f"{overall_metrics.get('mae', 'N/A'):.0f}" if overall_metrics.get('mae') is not None else 'N/A'
        rmse_value = f"{overall_metrics.get('rmse', 'N/A'):.0f}" if overall_metrics.get('rmse') is not None else 'N/A'
        naive_mae_value = f"{baseline_metrics.get('naive_mae', 'N/A'):.0f}" if baseline_metrics.get('naive_mae') is not None else 'N/A'
        seasonal_naive_mae_value = f"{baseline_metrics.get('seasonal_naive_mae', 'N/A'):.0f}" if baseline_metrics.get('seasonal_naive_mae') is not None else 'N/A'
        
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Scoring & Evaluation Report - {datetime.now().strftime('%Y-%m-%d %H:%M')}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
        .metric-card {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 15px; border-radius: 8px; text-align: center; }}
        .metric-value {{ font-size: 24px; font-weight: bold; margin: 5px 0; }}
        .metric-label {{ font-size: 14px; opacity: 0.9; }}
        .table-container {{ overflow-x: auto; margin: 20px 0; }}
        table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .plot-container {{ text-align: center; margin: 20px 0; }}
        .plot-container img {{ max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
        .info-section {{ background: #d1ecf1; border: 1px solid #bee5eb; padding: 15px; border-radius: 5px; margin: 20px 0; }}
        .info-section h3 {{ color: #0c5460; margin-top: 0; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Scoring & Evaluation Report</h1>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p><strong>Model Version:</strong> {model_metadata.get('training_date', 'Unknown')}</p>
        
        <div class="info-section">
            <h3>📋 Run Information</h3>
            <p><strong>Forecast Period:</strong> {forecast_results['forecast_start'].strftime('%Y-%m-%d %H:%M')} to {forecast_results['forecast_end'].strftime('%Y-%m-%d %H:%M')}</p>
            <p><strong>Evaluation Period:</strong> {evaluation_results['evaluation_start'].strftime('%Y-%m-%d %H:%M')} to {evaluation_results['evaluation_end'].strftime('%Y-%m-%d %H:%M')}</p>
            <p><strong>Last Data Update:</strong> {forecast_results['latest_demand'].strftime('%Y-%m-%d %H:%M')}</p>
        </div>
        
        <h2>🎯 Model Performance</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-value">{mae_value}</div>
                <div class="metric-label">MAE (MW)</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{rmse_value}</div>
                <div class="metric-label">RMSE (MW)</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{improvement_vs_naive:.1f}%</div>
                <div class="metric-label">vs Naive Baseline</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{improvement_vs_seasonal:.1f}%</div>
                <div class="metric-label">vs Seasonal Naive</div>
            </div>
        </div>
        
        <h2>📈 Visualizations</h2>
        <div class="plot-container">
            <img src="scoring_plots.png" alt="Scoring Plots">
        </div>
        
        <h2>📊 Baseline Comparison</h2>
        <div class="table-container">
            <table>
                <tr><th>Metric</th><th>Model</th><th>Naive Baseline</th><th>Seasonal Naive</th></tr>
                <tr><td>MAE (MW)</td><td>{mae_value}</td><td>{naive_mae_value}</td><td>{seasonal_naive_mae_value}</td></tr>
            </table>
        </div>
        
        <h2>⏰ Performance by Horizon</h2>
        <div class="table-container">
            <table>
                <tr><th>Horizon (h)</th><th>MAE (MW)</th><th>RMSE (MW)</th></tr>
"""
        
                # Add horizon metrics
        for horizon in sorted(evaluation_results['horizon_metrics'].keys()):
            metrics = evaluation_results['horizon_metrics'][horizon]
            horizon_mae = f"{metrics.get('mae', 'N/A'):.0f}" if metrics.get('mae') is not None else 'N/A'
            horizon_rmse = f"{metrics.get('rmse', 'N/A'):.0f}" if metrics.get('rmse') is not None else 'N/A'
            html_content += f"""
                <tr><td>{horizon}</td><td>{horizon_mae}</td><td>{horizon_rmse}</td></tr>
 """
        
        html_content += """
            </table>
        </div>
    </div>
</body>
</html>
"""
        
        return html_content
    
    def _print_summary(self, forecast_results: Dict[str, Any], 
                      evaluation_results: Dict[str, Any], 
                      model_metadata: Dict[str, Any]):
        """Print summary to terminal."""
        print("\n" + "=" * 60)
        print("SCORING & EVALUATION SUMMARY")
        print("=" * 60)
        
        print(f"Run ID: scoring_{datetime.now().strftime('%Y%m%d_%H%M')}")
        print(f"Model Version: {model_metadata.get('training_date', 'Unknown')}")
        print(f"Data Freshness: {forecast_results['latest_demand'].strftime('%Y-%m-%d %H:%M')}")
        
        print(f"\nForecast Window:")
        print(f"  Start: {forecast_results['forecast_start'].strftime('%Y-%m-%d %H:%M')}")
        print(f"  End: {forecast_results['forecast_end'].strftime('%Y-%m-%d %H:%M')}")
        print(f"  Duration: {self.forecast_horizon} hours")
        
        print(f"\nEvaluation Window:")
        print(f"  Start: {evaluation_results['evaluation_start'].strftime('%Y-%m-%d %H:%M')}")
        print(f"  End: {evaluation_results['evaluation_end'].strftime('%Y-%m-%d %H:%M')}")
        print(f"  Duration: {self.evaluation_window} hours")
        print(f"  Samples: {evaluation_results['evaluation_samples']:,}")
        
        print(f"\nModel Performance:")
        overall_metrics = evaluation_results['overall_metrics']
        baseline_metrics = evaluation_results['baseline_metrics']
        
        if 'mae' in overall_metrics:
            model_mae = overall_metrics['mae']
            print(f"  MAE: {model_mae:.0f} MW")
            
            # Calculate improvements
            naive_mae = baseline_metrics['naive_mae']
            seasonal_naive_mae = baseline_metrics['seasonal_naive_mae']
            
            if not np.isnan(naive_mae):
                improvement_vs_naive = (naive_mae - model_mae) / naive_mae * 100
                print(f"  vs Naive: {improvement_vs_naive:.1f}% improvement")
            
            if not np.isnan(seasonal_naive_mae):
                improvement_vs_seasonal = (seasonal_naive_mae - model_mae) / seasonal_naive_mae * 100
                print(f"  vs Seasonal Naive: {improvement_vs_seasonal:.1f}% improvement")
        
        if 'rmse' in overall_metrics:
            print(f"  RMSE: {overall_metrics['rmse']:.0f} MW")
        
        print("=" * 60)


def main():
    """Main function to run scoring and evaluation."""
    print("Starting Module 6 - Scoring & Evaluation...")
    
    # Initialize scoring engine
    engine = ScoringEngine()
    
    try:
        # Run scoring
        results = engine.run_scoring()
        
        print("Scoring and evaluation completed successfully!")
        
    except Exception as e:
        print(f"Scoring failed: {e}")
        raise


if __name__ == "__main__":
    main()
