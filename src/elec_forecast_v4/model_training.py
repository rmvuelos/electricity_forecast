"""
Model Training Module

Trains a single global LightGBM regressor for 72-hour electricity demand forecasting.
Supports optional hyperparameter tuning via Optuna and comprehensive model evaluation.
"""

import pandas as pd
import numpy as np
import json
import pickle
import yaml
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime
import logging

import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
import optuna
from optuna.samplers import TPESampler

from .config import config


class ModelTrainer:
    """Trains and evaluates LightGBM models for electricity demand forecasting."""
    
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
    
    def train_model(self) -> Dict[str, Any]:
        """
        Main method to train the forecasting model.
        
        Returns:
            Dictionary with training results and metadata
        """
        # Load features
        df = self._load_features()
        
        # Prepare data for training
        X, y, horizons, timestamps = self._prepare_training_data(df)
        
        # Check if tuning is enabled
        tuning_best_score = None
        if getattr(config, 'tuning_enabled', False):
            self.logger.info("Hyperparameter tuning enabled")
            best_params, tuning_best_score = self._tune_hyperparameters(X, y, horizons, timestamps)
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
        
        # Train per-horizon models
        horizon_models, train_results = self._train_per_horizon_models(X, y, horizons, timestamps, model_params)
        
        # Evaluate models on holdout
        evaluation_results = self._evaluate_models_holdout(horizon_models, X, y, horizons, timestamps)
        
        # Save models and metadata
        model_paths = self._save_models(horizon_models, model_params)
        metadata = self._save_metadata(model_paths, train_results, evaluation_results, model_params)
        
        results = {
            'model_paths': model_paths,
            'metadata': metadata,
            'train_results': train_results,
            'evaluation_results': evaluation_results,
            'model_params': model_params,
            'horizon_models': horizon_models
        }
        
        # Add tuning best score if available
        if tuning_best_score is not None:
            results['tuning_best_score'] = tuning_best_score
        
        # Generate HTML report
        self._generate_html_report(results)
        
        return results
    
    def _load_features(self) -> pd.DataFrame:
        """Load the engineered features."""
        features_path = self.data_dir / "features.parquet"
        
        if not features_path.exists():
            raise FileNotFoundError(f"Features file not found at {features_path}")
        
        df = pd.read_parquet(features_path)
        self.logger.info(f"Loaded features: {df.shape[0]} rows, {df.shape[1]} columns")
        
        return df
    
    def _prepare_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """Prepare data for training with horizon features, preserving temporal order."""
        # Remove rows with NaN values
        df_clean = df.dropna().sort_values('timestamp').reset_index(drop=True)
        
        # Create horizon features (1-72 hours ahead)
        horizons = getattr(config, 'train_horizons', list(range(1, 73)))
        
        # Create training data with horizon expansion, preserving original timestamps
        X_list = []
        y_list = []
        horizon_list = []
        timestamp_list = []
        
        for horizon in horizons:
            # Shift target by horizon
            y_horizon = df_clean['demand_mw'].shift(-horizon)
            
            # Create features for this horizon
            X_horizon = df_clean.copy()
            X_horizon['horizon'] = horizon
            
            # Keep timestamp for temporal splitting, remove target
            X_horizon = X_horizon.drop(['demand_mw'], axis=1, errors='ignore')
            
            # Remove rows where we don't have future target values
            valid_mask = ~y_horizon.isna()
            X_horizon = X_horizon[valid_mask]
            y_horizon = y_horizon[valid_mask]
            
            X_list.append(X_horizon)
            y_list.append(y_horizon)
            horizon_list.extend([horizon] * len(y_horizon))
            timestamp_list.extend(X_horizon['timestamp'].tolist())
        
        # Combine all horizons
        X = pd.concat(X_list, ignore_index=True)
        y = pd.concat(y_list, ignore_index=True)
        horizons_series = pd.Series(horizon_list)
        timestamps_series = pd.Series(timestamp_list)
        
        # Sort by timestamp to maintain temporal order
        sort_idx = timestamps_series.sort_values().index
        X = X.iloc[sort_idx].reset_index(drop=True)
        y = y.iloc[sort_idx].reset_index(drop=True)
        horizons_series = horizons_series.iloc[sort_idx].reset_index(drop=True)
        timestamps_series = timestamps_series.iloc[sort_idx].reset_index(drop=True)
        
        self.logger.info(f"Prepared training data: {len(X)} samples across {len(set(horizons))} horizons")
        self.logger.info(f"Time range: {timestamps_series.min()} to {timestamps_series.max()}")
        
        return X, y, horizons_series, timestamps_series
    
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
    
    def _tune_hyperparameters(self, X: pd.DataFrame, y: pd.Series, horizons: pd.Series, timestamps: pd.Series) -> Tuple[Dict[str, Any], float]:
        """Tune hyperparameters using Optuna with temporal cross-validation."""
        n_trials = getattr(config, 'tuning_trials', 50)
        
        def objective(trial):
            params = {
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'num_leaves': trial.suggest_int('num_leaves', 10, 100),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'n_estimators': trial.suggest_int('n_estimators', 200, 1000),  # Higher range for early stopping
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
            
            # Remove timestamp column
            X_no_timestamp = X.drop(['timestamp'], axis=1, errors='ignore')
            
            # Temporal cross-validation
            cv_scores = []
            tscv = TimeSeriesSplit(n_splits=3)
            
            for train_idx, val_idx in tscv.split(X_no_timestamp):
                X_train, X_val = X_no_timestamp.iloc[train_idx], X_no_timestamp.iloc[val_idx]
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
        
        optuna_path = self.reports_dir / "optuna_best_params.yaml"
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
        
        optuna_full_path = self.reports_dir / "optuna_full_results.json"
        with open(optuna_full_path, 'w') as f:
            json.dump(optuna_results, f, indent=2)
        
        self.logger.info(f"Hyperparameter tuning completed. Best RMSE: {study.best_value:.4f}")
        
        return best_params, study.best_value
    
    def _train_per_horizon_models(self, X: pd.DataFrame, y: pd.Series, horizons: pd.Series, 
                                 timestamps: pd.Series, params: Dict[str, Any]) -> Tuple[Dict[int, lgb.LGBMRegressor], Dict[str, Any]]:
        """Train separate models for each horizon with proper temporal splitting."""
        # Remove timestamp column before training
        X_no_timestamp = X.drop(['timestamp'], axis=1, errors='ignore')
        
        # Get unique horizons
        unique_horizons = sorted(horizons.unique())
        
        # Temporal split: use last 20% of time for holdout
        total_samples = len(X)
        holdout_size = int(0.2 * total_samples)
        train_val_size = total_samples - holdout_size
        
        # Split by time (not by row order)
        train_val_mask = timestamps <= timestamps.iloc[train_val_size - 1]
        holdout_mask = ~train_val_mask
        
        X_train_val = X_no_timestamp[train_val_mask]
        y_train_val = y[train_val_mask]
        horizons_train_val = horizons[train_val_mask]
        timestamps_train_val = timestamps[train_val_mask]
        
        X_holdout = X_no_timestamp[holdout_mask]
        y_holdout = y[holdout_mask]
        horizons_holdout = horizons[holdout_mask]
        timestamps_holdout = timestamps[holdout_mask]
        
        self.logger.info(f"Temporal split - Train/Val: {len(X_train_val)}, Holdout: {len(X_holdout)}")
        self.logger.info(f"Train/Val time range: {timestamps_train_val.min()} to {timestamps_train_val.max()}")
        self.logger.info(f"Holdout time range: {timestamps_holdout.min()} to {timestamps_holdout.max()}")
        
        # Train models for each horizon
        horizon_models = {}
        horizon_train_results = {}
        
        for horizon in unique_horizons:
            self.logger.info(f"Training model for horizon {horizon}")
            
            # Get data for this horizon
            horizon_mask = horizons_train_val == horizon
            X_horizon = X_train_val[horizon_mask]
            y_horizon = y_train_val[horizon_mask]
            
            if len(X_horizon) == 0:
                self.logger.warning(f"No data for horizon {horizon}, skipping")
                continue
            
            # Further split train/val for this horizon (80/20 of train_val data)
            horizon_train_size = int(0.8 * len(X_horizon))
            X_h_train = X_horizon.iloc[:horizon_train_size]
            y_h_train = y_horizon.iloc[:horizon_train_size]
            X_h_val = X_horizon.iloc[horizon_train_size:]
            y_h_val = y_horizon.iloc[horizon_train_size:]
            
            # Train model with early stopping
            model = lgb.LGBMRegressor(**params)
            model.fit(
                X_h_train, y_h_train,
                eval_set=[(X_h_val, y_h_val)],
                eval_metric='rmse',
                callbacks=[lgb.early_stopping(params['early_stopping_rounds'])]
            )
            
            # Predictions
            y_h_train_pred = model.predict(X_h_train)
            y_h_val_pred = model.predict(X_h_val)
            
            # Calculate metrics
            train_rmse = np.sqrt(mean_squared_error(y_h_train, y_h_train_pred))
            train_mae = mean_absolute_error(y_h_train, y_h_train_pred)
            val_rmse = np.sqrt(mean_squared_error(y_h_val, y_h_val_pred))
            val_mae = mean_absolute_error(y_h_val, y_h_val_pred)
            
            horizon_train_results[horizon] = {
                'train_rmse': train_rmse,
                'train_mae': train_mae,
                'val_rmse': val_rmse,
                'val_mae': val_mae,
                'train_size': len(X_h_train),
                'val_size': len(X_h_val),
                'feature_importance': dict(zip(X_horizon.columns, model.feature_importances_))
            }
            
            horizon_models[horizon] = model
            
            self.logger.info(f"Horizon {horizon} - Train RMSE: {train_rmse:.2f}, Val RMSE: {val_rmse:.2f}")
        
        # Aggregate results
        train_results = {
            'horizon_results': horizon_train_results,
            'total_models': len(horizon_models),
            'train_val_size': len(X_train_val),
            'holdout_size': len(X_holdout),
            'train_val_time_range': f"{timestamps_train_val.min()} to {timestamps_train_val.max()}",
            'holdout_time_range': f"{timestamps_holdout.min()} to {timestamps_holdout.max()}"
        }
        
        return horizon_models, train_results
    
    def _evaluate_models_holdout(self, horizon_models: Dict[int, lgb.LGBMRegressor], 
                                X: pd.DataFrame, y: pd.Series, horizons: pd.Series, 
                                timestamps: pd.Series) -> Dict[str, Any]:
        """Evaluate models on holdout set with meaningful baseline."""
        # Remove timestamp column
        X_no_timestamp = X.drop(['timestamp'], axis=1, errors='ignore')
        
        # Get holdout data (last 20% by time)
        total_samples = len(X)
        holdout_size = int(0.2 * total_samples)
        train_val_size = total_samples - holdout_size
        
        # Split by time
        train_val_mask = timestamps <= timestamps.iloc[train_val_size - 1]
        holdout_mask = ~train_val_mask
        
        X_holdout = X_no_timestamp[holdout_mask]
        y_holdout = y[holdout_mask]
        horizons_holdout = horizons[holdout_mask]
        timestamps_holdout = timestamps[holdout_mask]
        
        # Get original data for baseline calculation
        df_original = self._load_features()
        df_original = df_original.sort_values('timestamp').reset_index(drop=True)
        
        # Calculate predictions for each horizon
        horizon_predictions = {}
        horizon_baselines = {}
        
        for horizon in sorted(horizon_models.keys()):
            # Get holdout data for this horizon
            horizon_mask = horizons_holdout == horizon
            if not horizon_mask.any():
                continue
                
            X_h_holdout = X_holdout[horizon_mask]
            y_h_holdout = y_holdout[horizon_mask]
            timestamps_h_holdout = timestamps_holdout[horizon_mask]
            
            # Model predictions
            model = horizon_models[horizon]
            y_pred_horizon = model.predict(X_h_holdout)
            horizon_predictions[horizon] = y_pred_horizon
            
            # Seasonal naive baseline: y(t) = y(t-24) for same hour
            baseline_predictions = []
            for ts in timestamps_h_holdout:
                # Find the same hour 24 hours ago
                baseline_ts = ts - pd.Timedelta(hours=24)
                baseline_mask = df_original['timestamp'] == baseline_ts
                
                if baseline_mask.any():
                    baseline_val = df_original.loc[baseline_mask, 'demand_mw'].iloc[0]
                    baseline_predictions.append(baseline_val)
                else:
                    # If no exact match, use the closest available time
                    time_diff = abs(df_original['timestamp'] - baseline_ts)
                    closest_idx = time_diff.idxmin()
                    baseline_val = df_original.loc[closest_idx, 'demand_mw']
                    baseline_predictions.append(baseline_val)
            
            horizon_baselines[horizon] = baseline_predictions
        
        # Calculate overall metrics
        all_y_true = []
        all_y_pred = []
        all_y_baseline = []
        
        horizon_metrics = {}
        for horizon in sorted(horizon_models.keys()):
            if horizon not in horizon_predictions:
                continue
                
            horizon_mask = horizons_holdout == horizon
            y_h_holdout = y_holdout[horizon_mask]
            y_pred_horizon = horizon_predictions[horizon]
            y_baseline_horizon = horizon_baselines[horizon]
            
            # Horizon-specific metrics
            horizon_rmse = np.sqrt(mean_squared_error(y_h_holdout, y_pred_horizon))
            horizon_mae = mean_absolute_error(y_h_holdout, y_pred_horizon)
            baseline_mae = mean_absolute_error(y_h_holdout, y_baseline_horizon)
            
            horizon_metrics[horizon] = {
                'rmse': horizon_rmse,
                'mae': horizon_mae,
                'baseline_mae': baseline_mae,
                'improvement_over_baseline': (baseline_mae - horizon_mae) / baseline_mae * 100 if baseline_mae > 0 else 0,
                'n_samples': len(y_h_holdout)
            }
            
            # Collect for overall metrics
            all_y_true.extend(y_h_holdout.tolist())
            all_y_pred.extend(y_pred_horizon.tolist())
            all_y_baseline.extend(y_baseline_horizon)
        
        # Overall metrics
        overall_rmse = np.sqrt(mean_squared_error(all_y_true, all_y_pred))
        overall_mae = mean_absolute_error(all_y_true, all_y_pred)
        overall_baseline_mae = mean_absolute_error(all_y_true, all_y_baseline)
        
        evaluation_results = {
            'overall_rmse': overall_rmse,
            'overall_mae': overall_mae,
            'overall_baseline_mae': overall_baseline_mae,
            'overall_improvement_over_baseline': (overall_baseline_mae - overall_mae) / overall_baseline_mae * 100 if overall_baseline_mae > 0 else 0,
            'horizon_metrics': horizon_metrics,
            'holdout_size': len(X_holdout),
            'holdout_time_range': f"{timestamps_holdout.min()} to {timestamps_holdout.max()}",
            'evaluation_type': 'out-of-sample'
        }
        
        self.logger.info(f"Holdout evaluation - Overall MAE: {overall_mae:.2f}, Baseline MAE: {overall_baseline_mae:.2f}")
        self.logger.info(f"Improvement over baseline: {evaluation_results['overall_improvement_over_baseline']:.1f}%")
        
        return evaluation_results
    
    def _save_models(self, horizon_models: Dict[int, lgb.LGBMRegressor], params: Dict[str, Any]) -> Dict[int, str]:
        """Save the trained models for each horizon."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        model_paths = {}
        
        for horizon, model in horizon_models.items():
            model_path = self.models_dir / f"model_lgbm_h{horizon:02d}_{timestamp}.pkl"
            
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            
            model_paths[horizon] = str(model_path)
            self.logger.info(f"Model for horizon {horizon} saved to: {model_path}")
        
        # Save a global model (average of all horizons) for backward compatibility
        # This is a simplified approach - in practice you might want a more sophisticated ensemble
        global_model_path = self.models_dir / f"model_lgbm_global_{timestamp}.pkl"
        
        # For now, save the first model as global (this will be updated in scoring)
        first_horizon = list(horizon_models.keys())[0]
        global_model = horizon_models[first_horizon]
        
        with open(global_model_path, 'wb') as f:
            pickle.dump(global_model, f)
        
        model_paths['global'] = str(global_model_path)
        self.logger.info(f"Global model saved to: {global_model_path}")
        
        return model_paths
    
    def _save_metadata(self, model_paths: Dict[int, str], train_results: Dict[str, Any], 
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
                    # Convert key to string if it's a numpy integer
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
        
        # Get feature count from first horizon model
        first_horizon = list(train_results['horizon_results'].keys())[0]
        feature_count = len(train_results['horizon_results'][first_horizon]['feature_importance'])
        
        metadata = {
            'model_paths': model_paths,
            'training_date': datetime.now().isoformat(),
            'model_params': convert_numpy_types(model_params),
            'train_results': convert_numpy_types(train_results),
            'evaluation_results': convert_numpy_types(evaluation_results),
            'feature_count': feature_count,
            'total_models': train_results['total_models'],
            'train_val_size': train_results['train_val_size'],
            'holdout_size': train_results['holdout_size'],
            'train_val_time_range': train_results['train_val_time_range'],
            'holdout_time_range': train_results['holdout_time_range']
        }
        
        # Convert the entire metadata to ensure no numpy types remain
        metadata = convert_numpy_types(metadata)
        
        metadata_path = self.models_dir / "model_metadata.json"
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
    <title>Model Training Report - {metadata['training_date'][:10]}</title>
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
        .feature-importance {{ margin: 20px 0; }}
        .feature-item {{ display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #eee; }}
        .feature-name {{ font-weight: bold; }}
        .feature-score {{ color: #e74c3c; font-weight: bold; }}
        .horizon-metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 20px 0; }}
        .horizon-card {{ background: #ecf0f1; padding: 10px; border-radius: 5px; text-align: center; }}
        .horizon-title {{ font-weight: bold; color: #2c3e50; }}
        .horizon-value {{ color: #e74c3c; font-weight: bold; }}
        .tuning-section {{ background: #fff3cd; border: 1px solid #ffeaa7; padding: 15px; border-radius: 5px; margin: 20px 0; }}
        .tuning-section h3 {{ color: #856404; margin-top: 0; }}
        .config-section {{ background: #d1ecf1; border: 1px solid #bee5eb; padding: 15px; border-radius: 5px; margin: 20px 0; }}
        .config-section h3 {{ color: #0c5460; margin-top: 0; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Model Training Report</h1>
        <p><strong>Training Date:</strong> {metadata['training_date']}</p>
        <p><strong>Total Models:</strong> {metadata['total_models']}</p>
        <p><strong>Global Model Path:</strong> {metadata['model_paths']['global']}</p>
        
        <h2>📈 Training Summary</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-value">{metadata['train_val_size']:,}</div>
                <div class="metric-label">Train/Val Samples</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{metadata['holdout_size']:,}</div>
                <div class="metric-label">Holdout Samples</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{metadata['feature_count']}</div>
                <div class="metric-label">Features Used</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{metadata['total_models']}</div>
                <div class="metric-label">Models Trained</div>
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
                <div class="metric-value">{eval_results['overall_baseline_mae']:.2f}</div>
                <div class="metric-label">Baseline MAE</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{eval_results['overall_improvement_over_baseline']:.1f}%</div>
                <div class="metric-label">Improvement</div>
            </div>
        </div>
        

        
        <h2>⏰ Performance by Horizon</h2>
        <div class="horizon-metrics">
"""
        
        # Add horizon metrics
        horizon_metrics = eval_results['horizon_metrics']
        for horizon in sorted(horizon_metrics.keys()):
            metrics = horizon_metrics[horizon]
            html_content += f"""
            <div class="horizon-card">
                <div class="horizon-title">Horizon {horizon}h</div>
                <div class="horizon-value">MAE: {metrics['mae']:.2f}</div>
                <div class="horizon-value">Baseline: {metrics['baseline_mae']:.2f}</div>
                <div class="horizon-value">Improvement: {metrics['improvement_over_baseline']:.1f}%</div>
                <div style="font-size: 12px; color: #7f8c8d;">{metrics['n_samples']} samples</div>
            </div>
"""
        
        html_content += """
        </div>
        
        <h2>🔝 Top 10 Feature Importance</h2>
        <div class="feature-importance">
"""
        
        # Add feature importance from first horizon model
        first_horizon = list(train_results['horizon_results'].keys())[0]
        feature_importance = train_results['horizon_results'][first_horizon]['feature_importance']
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
        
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
            <p><strong>Best Parameters File:</strong> <code>reports/optuna_best_params.yaml</code></p>
            <p><em>Best parameters have been saved in YAML format for easy copying to config.yaml</em></p>
        </div>
"""
        
        html_content += """
    </div>
</body>
</html>
"""
        
        # Save HTML report
        report_path = self.reports_dir / "model_training.html"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        self.logger.info(f"HTML report saved to: {report_path}")
    
    def print_summary(self, results: Dict[str, Any]):
        """Print training summary to terminal."""
        print("\n" + "=" * 60)
        print("MODEL TRAINING SUMMARY")
        print("=" * 60)
        
        metadata = results['metadata']
        train_results = results['train_results']
        eval_results = results['evaluation_results']
        
        print(f"Training Date: {metadata['training_date']}")
        print(f"Total Models: {metadata['total_models']}")
        print(f"Train/Val Samples: {metadata['train_val_size']:,}")
        print(f"Holdout Samples: {metadata['holdout_size']:,}")
        print(f"Features Used: {metadata['feature_count']}")
        print(f"Train/Val Time Range: {metadata['train_val_time_range']}")
        print(f"Holdout Time Range: {metadata['holdout_time_range']}")
        
        print(f"\nHoldout Performance (Out-of-Sample):")
        print(f"  Overall RMSE: {eval_results['overall_rmse']:.2f}")
        print(f"  Overall MAE:  {eval_results['overall_mae']:.2f}")
        print(f"  Baseline MAE: {eval_results['overall_baseline_mae']:.2f}")
        print(f"  Improvement:  {eval_results['overall_improvement_over_baseline']:.1f}%")
        
        # Horizon performance summary
        horizon_metrics = eval_results['horizon_metrics']
        horizons = sorted(horizon_metrics.keys())
        
        print(f"\nPerformance by Horizon (Holdout):")
        for horizon in horizons[:10]:  # Show first 10 horizons
            metrics = horizon_metrics[horizon]
            print(f"  Horizon {horizon:2d}h: MAE={metrics['mae']:6.2f}, Baseline={metrics['baseline_mae']:6.2f}, "
                  f"Improvement={metrics['improvement_over_baseline']:5.1f}%")
        
        if len(horizons) > 10:
            print(f"  ... and {len(horizons) - 10} more horizons")
        
        # Top features from first horizon model
        first_horizon = list(train_results['horizon_results'].keys())[0]
        feature_importance = train_results['horizon_results'][first_horizon]['feature_importance']
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
        
        print(f"\nTop 10 Features (Horizon {first_horizon}):")
        for feature, importance in top_features:
            print(f"  {feature}: {importance:.4f}")
        
        print("=" * 60)


def main():
    """Main function to run model training."""
    print("Starting Module 5 - Model Training...")
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    try:
        # Train model
        results = trainer.train_model()
        
        # Print summary
        trainer.print_summary(results)
        
        print("Model training completed successfully!")
        
    except Exception as e:
        print(f"Model training failed: {e}")
        raise


if __name__ == "__main__":
    main()
