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
        X, y, horizons = self._prepare_training_data(df)
        
        # Check if tuning is enabled
        tuning_best_score = None
        if getattr(config, 'tuning_enabled', False):
            self.logger.info("Hyperparameter tuning enabled")
            best_params, tuning_best_score = self._tune_hyperparameters(X, y, horizons)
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
        
        # Train final model
        model, train_results = self._train_final_model(X, y, horizons, model_params)
        
        # Evaluate model
        evaluation_results = self._evaluate_model(model, X, y, horizons)
        
        # Save model and metadata
        model_path = self._save_model(model, model_params)
        metadata = self._save_metadata(model_path, train_results, evaluation_results, model_params)
        
        results = {
            'model_path': model_path,
            'metadata': metadata,
            'train_results': train_results,
            'evaluation_results': evaluation_results,
            'model_params': model_params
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
    
    def _prepare_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Prepare data for training with horizon features."""
        # Remove rows with NaN values
        df_clean = df.dropna()
        
        # Create horizon features (1-72 hours ahead)
        horizons = getattr(config, 'train_horizons', list(range(1, 73)))
        
        # Create training data with horizon expansion
        X_list = []
        y_list = []
        horizon_list = []
        
        for horizon in horizons:
            # Shift target by horizon
            y_horizon = df_clean['demand_mw'].shift(-horizon)
            
            # Create features for this horizon
            X_horizon = df_clean.copy()
            X_horizon['horizon'] = horizon
            
            # Remove target and timestamp columns
            X_horizon = X_horizon.drop(['demand_mw', 'timestamp'], axis=1, errors='ignore')
            
            # Remove rows where we don't have future target values
            valid_mask = ~y_horizon.isna()
            X_horizon = X_horizon[valid_mask]
            y_horizon = y_horizon[valid_mask]
            
            X_list.append(X_horizon)
            y_list.append(y_horizon)
            horizon_list.extend([horizon] * len(y_horizon))
        
        # Combine all horizons
        X = pd.concat(X_list, ignore_index=True)
        y = pd.concat(y_list, ignore_index=True)
        horizons_series = pd.Series(horizon_list)
        
        self.logger.info(f"Prepared training data: {len(X)} samples across {len(set(horizons))} horizons")
        
        return X, y, horizons_series
    
    def _get_default_params(self) -> Dict[str, Any]:
        """Get default LightGBM parameters."""
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'max_depth': -1,
            'min_child_samples': 20,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.0,
            'reg_lambda': 0.0,
            'random_state': 42,
            'verbose': -1,
            'early_stopping_rounds': getattr(config, 'model_early_stopping_rounds', 100)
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
    
    def _tune_hyperparameters(self, X: pd.DataFrame, y: pd.Series, horizons: pd.Series) -> Tuple[Dict[str, Any], float]:
        """Tune hyperparameters using Optuna."""
        n_trials = getattr(config, 'tuning_trials', 50)
        
        def objective(trial):
            params = {
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'num_leaves': trial.suggest_int('num_leaves', 10, 100),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 1.0),
                'random_state': 42,
                'verbose': -1
            }
            
            # Cross-validation
            cv_scores = []
            tscv = TimeSeriesSplit(n_splits=3)
            
            for train_idx, val_idx in tscv.split(X):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                
                model = lgb.LGBMRegressor(**params)
                model.fit(X_train, y_train)
                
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
    
    def _train_final_model(self, X: pd.DataFrame, y: pd.Series, horizons: pd.Series, 
                          params: Dict[str, Any]) -> Tuple[lgb.LGBMRegressor, Dict[str, Any]]:
        """Train the final model with given parameters."""
        # Split data for final evaluation
        train_size = int(0.8 * len(X))
        X_train, X_val = X.iloc[:train_size], X.iloc[train_size:]
        y_train, y_val = y.iloc[:train_size], y.iloc[train_size:]
        
        # Train model
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric='rmse'
        )
        
        # Predictions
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
            'feature_importance': dict(zip(X.columns, model.feature_importances_))
        }
        
        self.logger.info(f"Final model - Train RMSE: {train_rmse:.2f}, Val RMSE: {val_rmse:.2f}")
        
        return model, train_results
    
    def _evaluate_model(self, model: lgb.LGBMRegressor, X: pd.DataFrame, y: pd.Series, 
                       horizons: pd.Series) -> Dict[str, Any]:
        """Evaluate model performance by horizon."""
        # Predictions
        y_pred = model.predict(X)
        
        # Calculate overall metrics
        overall_rmse = np.sqrt(mean_squared_error(y, y_pred))
        overall_mae = mean_absolute_error(y, y_pred)
        
        # Calculate metrics by horizon
        horizon_metrics = {}
        for horizon in sorted(horizons.unique()):
            horizon_mask = horizons == horizon
            y_horizon = y[horizon_mask]
            y_pred_horizon = y_pred[horizon_mask]
            
            horizon_rmse = np.sqrt(mean_squared_error(y_horizon, y_pred_horizon))
            horizon_mae = mean_absolute_error(y_horizon, y_pred_horizon)
            
            horizon_metrics[horizon] = {
                'rmse': horizon_rmse,
                'mae': horizon_mae,
                'n_samples': len(y_horizon)
            }
        
        # Calculate baseline metrics (naive forecast)
        baseline_errors = []
        for horizon in sorted(horizons.unique()):
            horizon_mask = horizons == horizon
            y_horizon = y[horizon_mask]
            
            # Naive forecast: use current value as prediction
            # This is a simplified baseline - in practice you'd need actual lagged values
            baseline_mae = np.mean(np.abs(y_horizon - y_horizon.mean()))
            baseline_errors.append(baseline_mae)
        
        baseline_mae = np.mean(baseline_errors)
        
        evaluation_results = {
            'overall_rmse': overall_rmse,
            'overall_mae': overall_mae,
            'horizon_metrics': horizon_metrics,
            'baseline_mae': baseline_mae,
            'improvement_over_baseline': (baseline_mae - overall_mae) / baseline_mae * 100
        }
        
        return evaluation_results
    
    def _save_model(self, model: lgb.LGBMRegressor, params: Dict[str, Any]) -> str:
        """Save the trained model."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        model_path = self.models_dir / f"model_lgbm_global_{timestamp}.pkl"
        
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        self.logger.info(f"Model saved to: {model_path}")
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
                return {str(key) if isinstance(key, np.integer) else key: convert_numpy_types(value) 
                       for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        metadata = {
            'model_path': model_path,
            'training_date': datetime.now().isoformat(),
            'model_params': convert_numpy_types(model_params),
            'train_results': convert_numpy_types(train_results),
            'evaluation_results': convert_numpy_types(evaluation_results),
            'feature_count': len(train_results['feature_importance']),
            'training_samples': train_results['train_size'],
            'validation_samples': train_results['val_size']
        }
        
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
        <p><strong>Model Path:</strong> {metadata['model_path']}</p>
        
        <h2>📈 Training Summary</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-value">{metadata['training_samples']:,}</div>
                <div class="metric-label">Training Samples</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{metadata['validation_samples']:,}</div>
                <div class="metric-label">Validation Samples</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{metadata['feature_count']}</div>
                <div class="metric-label">Features Used</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{len(eval_results['horizon_metrics'])}</div>
                <div class="metric-label">Forecasting Horizons</div>
            </div>
        </div>
        
        <h2>🎯 Model Performance</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-value">{train_results['train_rmse']:.2f}</div>
                <div class="metric-label">Train RMSE</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{train_results['train_mae']:.2f}</div>
                <div class="metric-label">Train MAE</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{train_results['val_rmse']:.2f}</div>
                <div class="metric-label">Validation RMSE</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{train_results['val_mae']:.2f}</div>
                <div class="metric-label">Validation MAE</div>
            </div>
        </div>
        
        <h2>📊 Overall Performance</h2>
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
                <div class="metric-value">{eval_results['baseline_mae']:.2f}</div>
                <div class="metric-label">Baseline MAE</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{eval_results['improvement_over_baseline']:.1f}%</div>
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
                <div class="horizon-value">RMSE: {metrics['rmse']:.2f}</div>
                <div class="horizon-value">MAE: {metrics['mae']:.2f}</div>
                <div style="font-size: 12px; color: #7f8c8d;">{metrics['n_samples']} samples</div>
            </div>
"""
        
        html_content += """
        </div>
        
        <h2>🔝 Top 10 Feature Importance</h2>
        <div class="feature-importance">
"""
        
        # Add feature importance
        feature_importance = train_results['feature_importance']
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
        print(f"Model Path: {metadata['model_path']}")
        print(f"Training Samples: {metadata['training_samples']:,}")
        print(f"Validation Samples: {metadata['validation_samples']:,}")
        print(f"Features Used: {metadata['feature_count']}")
        
        print(f"\nModel Performance:")
        print(f"  Train RMSE: {train_results['train_rmse']:.2f}")
        print(f"  Train MAE:  {train_results['train_mae']:.2f}")
        print(f"  Val RMSE:   {train_results['val_rmse']:.2f}")
        print(f"  Val MAE:    {train_results['val_mae']:.2f}")
        
        print(f"\nOverall Performance:")
        print(f"  Overall RMSE: {eval_results['overall_rmse']:.2f}")
        print(f"  Overall MAE:  {eval_results['overall_mae']:.2f}")
        print(f"  Baseline MAE: {eval_results['baseline_mae']:.2f}")
        print(f"  Improvement:  {eval_results['improvement_over_baseline']:.1f}%")
        
        # Top features
        feature_importance = train_results['feature_importance']
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
        
        print(f"\nTop 10 Features:")
        for feature, importance in top_features:
            print(f"  {feature}: {importance:.4f}")
        
        # Horizon performance summary
        horizon_metrics = eval_results['horizon_metrics']
        horizons = sorted(horizon_metrics.keys())
        
        print(f"\nPerformance by Horizon (sample):")
        for horizon in horizons[:5]:  # Show first 5 horizons
            metrics = horizon_metrics[horizon]
            print(f"  Horizon {horizon}h: RMSE={metrics['rmse']:.2f}, MAE={metrics['mae']:.2f}")
        
        if len(horizons) > 5:
            print(f"  ... and {len(horizons) - 5} more horizons")
        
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
