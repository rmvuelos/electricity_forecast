"""
Model Training Module - Global Direct Model

Trains a single global LightGBM regressor for 72-hour electricity demand forecasting
using issue-time lags. The model learns to predict demand at any horizon (1-72 hours)
using features computed at forecast issue time (t0).

Features include:
- Issue-time demand lags (y[t0-1], y[t0-2], etc.)
- Calendar features for target time (t0+h)
- Weather features for target time (t0+h)
- Horizon feature (integer hours ahead)
- No target-time lags or future-dependent features
"""

import pandas as pd
import numpy as np
import json
import pickle
import yaml
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime, timedelta
import logging

import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
import optuna
from optuna.samplers import TPESampler

from .config import config
from .feature_engineering import GlobalDirectFeatureEngineer


class GlobalDirectModelTrainer:
    """Trains and evaluates a global LightGBM model for electricity demand forecasting."""
    
    def __init__(self):
        self.data_dir = Path(config.data_dir).parent / "processed"
        self.models_dir = Path("models")
        self.reports_dir = Path(config.reports_dir)
        
        # Create output directories
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        logging.basicConfig(level=getattr(logging, config.log_level))
        self.logger = logging.getLogger(__name__)
        
        # Initialize feature engineer
        self.feature_engineer = GlobalDirectFeatureEngineer()
    
    def train_model(self) -> Dict[str, Any]:
        """
        Main method to train the global direct forecasting model.
        
        Returns:
            Dictionary with training results and metadata
        """
        # Load and engineer features
        df = self._load_and_engineer_features()
        
        # Prepare data for training
        X, y, timestamps = self._prepare_training_data(df)
        
        # Check if tuning is enabled
        tuning_best_score = None
        if getattr(config, 'tuning_enabled', False):
            self.logger.info("Hyperparameter tuning enabled")
            best_params, tuning_best_score = self._tune_hyperparameters(X, y, timestamps)
            model_params = best_params
        else:
            # Check if we have config parameters
            config_params = [
                'num_leaves', 'learning_rate', 'n_estimators', 'max_depth',
                'min_child_samples', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda'
            ]
            has_config_params = any(getattr(config, param, None) is not None for param in config_params)
            
            if has_config_params:
                self.logger.info("Using config-specified model parameters")
            else:
                self.logger.info("Using default model parameters")
            
            model_params = self._get_default_params()
        
        # Train global model with temporal validation
        model, train_results = self._train_global_model(X, y, timestamps, model_params)
        
        # Evaluate model on holdout
        evaluation_results = self._evaluate_model_holdout(model, X, y, timestamps)
        
        # Save model and metadata
        model_path = self._save_model(model, model_params)
        metadata = self._save_metadata(model_path, train_results, evaluation_results, model_params)
        
        results = {
            'model_path': model_path,
            'metadata': metadata,
            'train_results': train_results,
            'evaluation_results': evaluation_results,
            'model_params': model_params,
            'model': model
        }
        
        # Add tuning best score if available
        if tuning_best_score is not None:
            results['tuning_best_score'] = tuning_best_score
        
        # Generate HTML report
        self._generate_html_report(results)
        
        return results
    
    def _load_and_engineer_features(self) -> pd.DataFrame:
        """Load and engineer features using the global direct approach."""
        # Check if features already exist
        features_path = self.data_dir / "features_global_direct.parquet"
        
        if features_path.exists():
            self.logger.info(f"Loading existing features from {features_path}")
            df = pd.read_parquet(features_path)
        else:
            self.logger.info("Engineering features using global direct approach")
            df = self.feature_engineer.engineer_features()
            
            # Save features for future use
            self.feature_engineer.save_features(df)
            self.feature_engineer.save_registry()
        
        self.logger.info(f"Loaded features: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def _prepare_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Prepare data for training the global model."""
        # Remove rows with NaN values
        df_clean = df.dropna().copy()
        
        # Sort by issue timestamp to maintain temporal order
        df_clean = df_clean.sort_values('issue_timestamp').reset_index(drop=True)
        
        # Separate features and target
        feature_cols = [col for col in df_clean.columns 
                       if col not in ['issue_timestamp', 'target_timestamp', 'target_demand_mw']]
        
        X = df_clean[feature_cols].copy()
        y = df_clean['target_demand_mw'].copy()
        timestamps = df_clean['issue_timestamp'].copy()
        
        self.logger.info(f"Prepared training data: {len(X)} samples")
        self.logger.info(f"Time range: {timestamps.min()} to {timestamps.max()}")
        self.logger.info(f"Horizon range: {X['horizon'].min()} to {X['horizon'].max()} hours")
        self.logger.info(f"Features: {len(feature_cols)}")
        
        return X, y, timestamps
    
    def _get_default_params(self) -> Dict[str, Any]:
        """Get default LightGBM parameters with conservative defaults."""
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,  # Lower learning rate for better generalization
            'n_estimators': 500,    # Higher n_estimators to let early stopping work
            'max_depth': 6,         # Moderate depth to prevent overfitting
            'min_child_samples': 20,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,       # L1 regularization
            'reg_lambda': 0.1,      # L2 regularization
            'random_state': 42,
            'verbose': -1,
            'early_stopping_rounds': getattr(config, 'model_early_stopping_rounds', 50)
        }
        
        # Override with config parameters if they exist
        config_params = [
            'num_leaves', 'learning_rate', 'n_estimators', 'max_depth',
            'min_child_samples', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda'
        ]
        
        for param in config_params:
            config_value = getattr(config, param, None)
            if config_value is not None:
                params[param] = config_value
        
        return params
    
    def _tune_hyperparameters(self, X: pd.DataFrame, y: pd.Series, timestamps: pd.Series) -> Tuple[Dict[str, Any], float]:
        """Tune hyperparameters using Optuna with temporal cross-validation."""
        n_trials = getattr(config, 'tuning_trials', 50)
        
        def objective(trial):
            params = {
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'num_leaves': trial.suggest_int('num_leaves', 10, 100),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 1.0),
                'random_state': 42,
                'verbose': -1,
                'early_stopping_rounds': 50
            }
            
            # Temporal cross-validation
            cv_scores = []
            tscv = TimeSeriesSplit(n_splits=3)
            
            for train_idx, val_idx in tscv.split(X):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                
                model = lgb.LGBMRegressor(**params)
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    eval_metric='rmse',
                    callbacks=[lgb.early_stopping(params['early_stopping_rounds'])]
                )
                
                y_pred = model.predict(X_val)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                cv_scores.append(rmse)
            
            return np.mean(cv_scores)
        
        # Run optimization
        study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)
        
        # Save best parameters
        best_params = study.best_params
        best_params.update({
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'random_state': 42,
            'verbose': -1,
            'early_stopping_rounds': getattr(config, 'model_early_stopping_rounds', 100)
        })
        
        # Save only the best parameters in YAML format for easy copying to config
        best_params_yaml = {
            'num_leaves': best_params['num_leaves'],
            'learning_rate': best_params['learning_rate'],
            'n_estimators': best_params['n_estimators'],
            'max_depth': best_params['max_depth'],
            'min_child_samples': best_params['min_child_samples'],
            'subsample': best_params['subsample'],
            'colsample_bytree': best_params['colsample_bytree'],
            'reg_alpha': best_params['reg_alpha'],
            'reg_lambda': best_params['reg_lambda']
        }
        
        optuna_path = self.reports_dir / "optuna_best_params_global_direct.yaml"
        with open(optuna_path, 'w') as f:
            yaml.dump(best_params_yaml, f, default_flow_style=False, indent=2)
        
        # Save full Optuna results for reference
        optuna_results = {
            'best_params': best_params,
            'best_value': study.best_value,
            'n_trials': n_trials,
            'trials': [
                {
                    'number': trial.number,
                    'value': trial.value,
                    'params': trial.params
                }
                for trial in study.trials
            ]
        }
        
        optuna_full_path = self.reports_dir / "optuna_full_results_global_direct.json"
        with open(optuna_full_path, 'w') as f:
            json.dump(optuna_results, f, indent=2)
        
        self.logger.info(f"Hyperparameter tuning completed. Best RMSE: {study.best_value:.4f}")
        
        return best_params, study.best_value
    
    def _train_global_model(self, X: pd.DataFrame, y: pd.Series, timestamps: pd.Series, 
                           params: Dict[str, Any]) -> Tuple[lgb.LGBMRegressor, Dict[str, Any]]:
        """Train the global model with proper temporal splitting."""
        # Temporal split: use last 20% of time for holdout
        total_samples = len(X)
        holdout_size = int(0.2 * total_samples)
        train_val_size = total_samples - holdout_size
        
        # Split by time (not by row order)
        train_val_mask = timestamps <= timestamps.iloc[train_val_size - 1]
        holdout_mask = ~train_val_mask
        
        X_train_val = X[train_val_mask]
        y_train_val = y[train_val_mask]
        timestamps_train_val = timestamps[train_val_mask]
        
        X_holdout = X[holdout_mask]
        y_holdout = y[holdout_mask]
        timestamps_holdout = timestamps[holdout_mask]
        
        self.logger.info(f"Temporal split - Train/Val: {len(X_train_val)}, Holdout: {len(X_holdout)}")
        self.logger.info(f"Train/Val time range: {timestamps_train_val.min()} to {timestamps_train_val.max()}")
        self.logger.info(f"Holdout time range: {timestamps_holdout.min()} to {timestamps_holdout.max()}")
        
        # Further split train/val for early stopping (80/20 of train_val data)
        train_size = int(0.8 * len(X_train_val))
        X_train = X_train_val.iloc[:train_size]
        y_train = y_train_val.iloc[:train_size]
        X_val = X_train_val.iloc[train_size:]
        y_val = y_train_val.iloc[train_size:]
        
        # Calculate sample weights (optional: weight longer horizons slightly more)
        sample_weights = np.sqrt(X_train['horizon'].values)
        
        # Train model with early stopping
        self.logger.info("Training global model with early stopping")
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric='rmse',
            callbacks=[lgb.early_stopping(params['early_stopping_rounds'])],
            sample_weight=sample_weights
        )
        
        # Predictions on train/val sets
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        
        # Calculate metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        train_mae = mean_absolute_error(y_train, y_train_pred)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        val_mae = mean_absolute_error(y_val, y_val_pred)
        
        train_results = {
            'train_rmse': train_rmse,
            'train_mae': train_mae,
            'val_rmse': val_rmse,
            'val_mae': val_mae,
            'train_size': len(X_train),
            'val_size': len(X_val),
            'holdout_size': len(X_holdout),
            'train_val_time_range': f"{timestamps_train_val.min()} to {timestamps_train_val.max()}",
            'holdout_time_range': f"{timestamps_holdout.min()} to {timestamps_holdout.max()}",
            'feature_importance': dict(zip(X.columns, model.feature_importances_))
        }
        
        self.logger.info(f"Training completed - Train RMSE: {train_rmse:.2f}, Val RMSE: {val_rmse:.2f}")
        
        return model, train_results
    
    def _evaluate_model_holdout(self, model: lgb.LGBMRegressor, X: pd.DataFrame, y: pd.Series, 
                               timestamps: pd.Series) -> Dict[str, Any]:
        """Evaluate model on holdout set with meaningful baseline."""
        # Get holdout data (last 20% by time)
        total_samples = len(X)
        holdout_size = int(0.2 * total_samples)
        train_val_size = total_samples - holdout_size
        
        # Split by time
        train_val_mask = timestamps <= timestamps.iloc[train_val_size - 1]
        holdout_mask = ~train_val_mask
        
        X_holdout = X[holdout_mask]
        y_holdout = y[holdout_mask]
        timestamps_holdout = timestamps[holdout_mask]
        
        # Model predictions
        y_pred_holdout = model.predict(X_holdout)
        
        # Calculate baseline predictions (seasonal naive)
        baseline_24h = []
        baseline_168h = []
        
        # Load original data for baseline calculation
        demand_df = pd.read_parquet(Path(config.data_dir) / "ree.parquet")
        demand_df['timestamp'] = pd.to_datetime(demand_df['timestamp'])
        demand_df = demand_df.sort_values('timestamp').reset_index(drop=True)
        
        for idx, row in X_holdout.iterrows():
            issue_time = timestamps_holdout.loc[idx]
            horizon = row['horizon']
            target_time = issue_time + timedelta(hours=horizon)
            
            # Naive-24: y[t0+h-24]
            baseline_24_time = target_time - timedelta(hours=24)
            baseline_24_val = self._get_demand_at_time(demand_df, baseline_24_time)
            baseline_24h.append(baseline_24_val)
            
            # Naive-168: y[t0+h-168] (weekly)
            baseline_168_time = target_time - timedelta(hours=168)
            baseline_168_val = self._get_demand_at_time(demand_df, baseline_168_time)
            baseline_168h.append(baseline_168_val)
        
        # Calculate metrics by horizon
        horizon_metrics = {}
        for horizon in sorted(X_holdout['horizon'].unique()):
            horizon_mask = X_holdout['horizon'] == horizon
            y_h_holdout = y_holdout[horizon_mask]
            y_pred_horizon = y_pred_holdout[horizon_mask]
            baseline_24_horizon = np.array(baseline_24h)[horizon_mask]
            baseline_168_horizon = np.array(baseline_168h)[horizon_mask]
            
            # Horizon-specific metrics
            horizon_rmse = np.sqrt(mean_squared_error(y_h_holdout, y_pred_horizon))
            horizon_mae = mean_absolute_error(y_h_holdout, y_pred_horizon)
            baseline_24_mae = mean_absolute_error(y_h_holdout, baseline_24_horizon)
            baseline_168_mae = mean_absolute_error(y_h_holdout, baseline_168_horizon)
            
            horizon_metrics[horizon] = {
                'rmse': horizon_rmse,
                'mae': horizon_mae,
                'baseline_24h_mae': baseline_24_mae,
                'baseline_168h_mae': baseline_168_mae,
                'improvement_vs_24h': (baseline_24_mae - horizon_mae) / baseline_24_mae * 100 if baseline_24_mae > 0 else 0,
                'improvement_vs_168h': (baseline_168_mae - horizon_mae) / baseline_168_mae * 100 if baseline_168_mae > 0 else 0,
                'n_samples': len(y_h_holdout)
            }
        
        # Overall metrics
        overall_rmse = np.sqrt(mean_squared_error(y_holdout, y_pred_holdout))
        overall_mae = mean_absolute_error(y_holdout, y_pred_holdout)
        overall_baseline_24_mae = mean_absolute_error(y_holdout, baseline_24h)
        overall_baseline_168_mae = mean_absolute_error(y_holdout, baseline_168h)
        
        evaluation_results = {
            'overall_rmse': overall_rmse,
            'overall_mae': overall_mae,
            'overall_baseline_24h_mae': overall_baseline_24_mae,
            'overall_baseline_168h_mae': overall_baseline_168_mae,
            'overall_improvement_vs_24h': (overall_baseline_24_mae - overall_mae) / overall_baseline_24_mae * 100 if overall_baseline_24_mae > 0 else 0,
            'overall_improvement_vs_168h': (overall_baseline_168_mae - overall_mae) / overall_baseline_168_mae * 100 if overall_baseline_168_mae > 0 else 0,
            'horizon_metrics': horizon_metrics,
            'holdout_size': len(X_holdout),
            'holdout_time_range': f"{timestamps_holdout.min()} to {timestamps_holdout.max()}",
            'evaluation_type': 'out-of-sample'
        }
        
        self.logger.info(f"Holdout evaluation - Overall MAE: {overall_mae:.2f}")
        self.logger.info(f"Improvement vs Naive-24h: {evaluation_results['overall_improvement_vs_24h']:.1f}%")
        self.logger.info(f"Improvement vs Naive-168h: {evaluation_results['overall_improvement_vs_168h']:.1f}%")
        
        return evaluation_results
    
    def _get_demand_at_time(self, df: pd.DataFrame, timestamp: pd.Timestamp) -> float:
        """Get demand value at a specific timestamp, with interpolation if needed."""
        # Try exact match first
        exact_match = df[df['timestamp'] == timestamp]
        if len(exact_match) > 0:
            return exact_match.iloc[0]['demand_mw']
        
        # If no exact match, find closest timestamp
        time_diff = abs(df['timestamp'] - timestamp)
        closest_idx = time_diff.idxmin()
        return df.loc[closest_idx, 'demand_mw']
    
    def _save_model(self, model: lgb.LGBMRegressor, params: Dict[str, Any]) -> str:
        """Save the trained global model."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        model_path = self.models_dir / f"model_global_direct_{timestamp}.pkl"
        
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        self.logger.info(f"Global model saved to: {model_path}")
        return str(model_path)
    
    def _save_metadata(self, model_path: str, train_results: Dict[str, Any], 
                      evaluation_results: Dict[str, Any], model_params: Dict[str, Any]) -> Dict[str, Any]:
        """Save model metadata."""
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                converted_dict = {}
                for key, value in obj.items():
                    if isinstance(key, (np.integer, np.int64)):
                        converted_key = str(int(key))
                    else:
                        converted_key = key
                    converted_dict[converted_key] = convert_numpy_types(value)
                return converted_dict
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        metadata = {
            'model_path': model_path,
            'model_type': 'Global Direct (Issue-Time Lags)',
            'training_date': datetime.now().isoformat(),
            'model_params': convert_numpy_types(model_params),
            'train_results': convert_numpy_types(train_results),
            'evaluation_results': convert_numpy_types(evaluation_results),
            'feature_config': {
                'issue_time_lags': self.feature_engineer.issue_time_lags,
                'horizons_range': [1, 72],
                'feature_count': len(train_results['feature_importance'])
            }
        }
        
        # Convert the entire metadata to ensure no numpy types remain
        metadata = convert_numpy_types(metadata)
        
        metadata_path = self.models_dir / "model_metadata_global_direct.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.info(f"Metadata saved to: {metadata_path}")
        return metadata
    
    def _generate_html_report(self, results: Dict[str, Any]):
        """Generate HTML report with training results and visualizations."""
        metadata = results['metadata']
        train_results = results['train_results']
        eval_results = results['evaluation_results']
        model_params = results['model_params']
        
        # Create HTML content
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Global Direct Model Training Report - {metadata['training_date'][:10]}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
        .metric-card {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 15px; border-radius: 8px; text-align: center; }}
        .metric-value {{ font-size: 24px; font-weight: bold; margin: 5px 0; }}
        .metric-label {{ font-size: 14px; opacity: 0.9; }}
        .model-type {{ background: #e8f5e8; border: 1px solid #4caf50; padding: 15px; border-radius: 5px; margin: 20px 0; }}
        .model-type h3 {{ color: #2e7d32; margin-top: 0; }}
        .horizon-metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 20px 0; }}
        .horizon-card {{ background: #ecf0f1; padding: 10px; border-radius: 5px; text-align: center; }}
        .horizon-title {{ font-weight: bold; color: #2c3e50; }}
        .horizon-value {{ color: #e74c3c; font-weight: bold; }}
        .feature-importance {{ margin: 20px 0; }}
        .feature-item {{ display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #eee; }}
        .feature-name {{ font-weight: bold; }}
        .feature-score {{ color: #e74c3c; font-weight: bold; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🌍 Global Direct Model Training Report</h1>
        
        <div class="model-type">
            <h3>Model Type: Global Direct (Issue-Time Lags)</h3>
            <p><strong>Training Date:</strong> {metadata['training_date']}</p>
            <p><strong>Model Path:</strong> {metadata['model_path']}</p>
            <p><strong>Issue-Time Lags:</strong> {metadata['feature_config']['issue_time_lags']}</p>
            <p><strong>Horizons:</strong> {metadata['feature_config']['horizons_range'][0]}-{metadata['feature_config']['horizons_range'][1]} hours</p>
        </div>
        
        <h2>📈 Training Summary</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-value">{train_results['train_size']:,}</div>
                <div class="metric-label">Train Samples</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{train_results['val_size']:,}</div>
                <div class="metric-label">Validation Samples</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{train_results['holdout_size']:,}</div>
                <div class="metric-label">Holdout Samples</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{metadata['feature_config']['feature_count']}</div>
                <div class="metric-label">Features</div>
            </div>
        </div>
        
        <h2>🎯 Holdout Performance (Out-of-Sample)</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-value">{eval_results['overall_rmse']:.2f}</div>
                <div class="metric-label">Overall RMSE</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{eval_results['overall_mae']:.2f}</div>
                <div class="metric-label">Overall MAE</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{eval_results['overall_improvement_vs_24h']:.1f}%</div>
                <div class="metric-label">vs Naive-24h</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{eval_results['overall_improvement_vs_168h']:.1f}%</div>
                <div class="metric-label">vs Naive-168h</div>
            </div>
        </div>
        
        <h2>⏰ Performance by Horizon</h2>
        <div class="horizon-metrics">
"""
        
        # Add horizon metrics (show first 12 horizons)
        horizon_metrics = eval_results['horizon_metrics']
        for horizon in sorted(horizon_metrics.keys())[:12]:
            metrics = horizon_metrics[horizon]
            html_content += f"""
            <div class="horizon-card">
                <div class="horizon-title">Horizon {horizon}h</div>
                <div class="horizon-value">MAE: {metrics['mae']:.2f}</div>
                <div class="horizon-value">vs 24h: {metrics['improvement_vs_24h']:.1f}%</div>
                <div class="horizon-value">vs 168h: {metrics['improvement_vs_168h']:.1f}%</div>
                <div style="font-size: 12px; color: #7f8c8d;">{metrics['n_samples']} samples</div>
            </div>
"""
        
        html_content += """
        </div>
        
        <h2>🔝 Top 15 Feature Importance</h2>
        <div class="feature-importance">
"""
        
        # Add feature importance
        feature_importance = train_results['feature_importance']
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:15]
        
        for feature, importance in top_features:
            html_content += f"""
            <div class="feature-item">
                <span class="feature-name">{feature}</span>
                <span class="feature-score">{importance:.4f}</span>
            </div>
"""
        
        html_content += """
        </div>
        
        <h2>⚙️ Model Configuration</h2>
        <div class="config-section">
            <h3>Model Parameters</h3>
            <div class="table-container">
                <table>
                    <tr><th>Parameter</th><th>Value</th></tr>
"""
        
        # Add model parameters
        for param, value in model_params.items():
            if param not in ['objective', 'metric', 'boosting_type', 'random_state', 'verbose']:
                html_content += f"""
                    <tr><td>{param}</td><td>{value}</td></tr>
"""
        
        html_content += """
                </table>
            </div>
        </div>
"""
        
        # Add tuning information if enabled
        if getattr(config, 'tuning_enabled', False):
            html_content += f"""
        <div class="tuning-section">
            <h3>🔧 Hyperparameter Tuning Results</h3>
            <p><strong>Tuning Enabled:</strong> Yes</p>
            <p><strong>Number of Trials:</strong> {getattr(config, 'tuning_trials', 50)}</p>
            <p><strong>Best CV Score:</strong> {results.get('tuning_best_score', 'N/A')}</p>
            <p><strong>Best Parameters File:</strong> <code>reports/optuna_best_params_global_direct.yaml</code></p>
        </div>
"""
        
        html_content += """
    </div>
</body>
</html>
"""
        
        # Save HTML report
        report_path = self.reports_dir / "model_training_global_direct.html"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        self.logger.info(f"HTML report saved to: {report_path}")
    
    def print_summary(self, results: Dict[str, Any]):
        """Print training summary to terminal."""
        print("\n" + "=" * 60)
        print("GLOBAL DIRECT MODEL TRAINING SUMMARY")
        print("=" * 60)
        
        metadata = results['metadata']
        train_results = results['train_results']
        eval_results = results['evaluation_results']
        
        print(f"Model Type: Global Direct (Issue-Time Lags)")
        print(f"Training Date: {metadata['training_date']}")
        print(f"Model Path: {metadata['model_path']}")
        print(f"Issue-Time Lags: {metadata['feature_config']['issue_time_lags']}")
        print(f"Horizons: {metadata['feature_config']['horizons_range'][0]}-{metadata['feature_config']['horizons_range'][1]} hours")
        print(f"Train Samples: {train_results['train_size']:,}")
        print(f"Validation Samples: {train_results['val_size']:,}")
        print(f"Holdout Samples: {train_results['holdout_size']:,}")
        print(f"Features: {metadata['feature_config']['feature_count']}")
        print(f"Train/Val Time Range: {train_results['train_val_time_range']}")
        print(f"Holdout Time Range: {train_results['holdout_time_range']}")
        
        print(f"\nHoldout Performance (Out-of-Sample):")
        print(f"  Overall RMSE: {eval_results['overall_rmse']:.2f}")
        print(f"  Overall MAE:  {eval_results['overall_mae']:.2f}")
        print(f"  vs Naive-24h: {eval_results['overall_improvement_vs_24h']:.1f}%")
        print(f"  vs Naive-168h: {eval_results['overall_improvement_vs_168h']:.1f}%")
        
        # Horizon performance summary
        horizon_metrics = eval_results['horizon_metrics']
        horizons = sorted(horizon_metrics.keys())
        
        print(f"\nPerformance by Horizon (Holdout) - First 10:")
        for horizon in horizons[:10]:
            metrics = horizon_metrics[horizon]
            print(f"  Horizon {horizon:2d}h: MAE={metrics['mae']:6.2f}, "
                  f"vs24h={metrics['improvement_vs_24h']:5.1f}%, "
                  f"vs168h={metrics['improvement_vs_168h']:5.1f}%")
        
        if len(horizons) > 10:
            print(f"  ... and {len(horizons) - 10} more horizons")
        
        # Top features
        feature_importance = train_results['feature_importance']
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
        
        print(f"\nTop 10 Features:")
        for feature, importance in top_features:
            print(f"  {feature}: {importance:.4f}")
        
        print("=" * 60)


def main():
    """Main function to run model training."""
    print("Starting Module 5 - Global Direct Model Training...")
    
    # Initialize trainer
    trainer = GlobalDirectModelTrainer()
    
    try:
        # Train model
        results = trainer.train_model()
        
        # Print summary
        trainer.print_summary(results)
        
        print("Global Direct Model Training completed successfully!")
        
    except Exception as e:
        print(f"Model training failed: {e}")
        raise


if __name__ == "__main__":
    main()
