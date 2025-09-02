"""
Centralized configuration management for the electricity forecasting system.

Loads configuration from config.yaml for non-secrets and .env for secrets,
combining them into a single immutable settings object.
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    """Immutable configuration object containing all system settings."""
    
    # Data directories
    data_dir: str
    reports_dir: str
    logs_dir: str
    
    # Ingestion settings
    ingestion_mode: str  # "range" | "last_n_days"
    ingestion_from: Optional[str]  # Start date (YYYY-MM-DD)
    ingestion_to: Optional[str]    # End date (YYYY-MM-DD)
    ingestion_last_n_days: int
    
    # HTTP settings
    http_timeout_seconds: int
    http_max_retries: int
    
    # API endpoints
    ree_api_base: str
    weather_api_base: str
    
    # Fallback: Use mock data if API is unavailable
    use_mock_data: bool
    
    # Weather API location (Madrid, Spain)
    weather_latitude: float
    weather_longitude: float
    
    # Logging
    log_level: str
    
    # Model type configuration
    model_type: str  # "global_direct" | "per_horizon" | "legacy"
    
    # Feature Engineering settings
    fourier_daily_k: int
    fourier_weekly_k: int
    issue_time_lags: list  # Issue-time lags for global direct model
    lags_demand_short: list
    lags_demand_daily: list
    lags_temp: list
    lags_humidity: list
    lags_wind_speed: list
    
    # Model Training settings
    train_horizons: list
    train_validation_scheme: str
    train_validation_folds: int
    train_metric_primary: str
    tuning_enabled: bool
    tuning_trials: int
    model_early_stopping_rounds: int
    
    # Scoring & Evaluation settings
    scoring_models_in: str
    scoring_features_in: str
    scoring_forecasts_out: str
    scoring_reports_out: str
    scoring_forecast_horizon: int
    scoring_evaluation_window: int
    scoring_evaluation_metrics: list
    
    # Dashboard settings
    dashboard_forecasts_in: str
    dashboard_reports_in: str
    dashboard_refresh_interval: int
    dashboard_history_length: int
    dashboard_pages: list
    
    # Optional settings (with defaults)
    scoring_as_of: Optional[str] = None
    
    # LightGBM Hyperparameters (optional - can be overridden by tuning)
    num_leaves: Optional[int] = None
    learning_rate: Optional[float] = None
    n_estimators: Optional[int] = None
    max_depth: Optional[int] = None
    min_child_samples: Optional[int] = None
    subsample: Optional[float] = None
    colsample_bytree: Optional[float] = None
    reg_alpha: Optional[float] = None
    reg_lambda: Optional[float] = None
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.ingestion_mode not in ["range", "last_n_days"]:
            raise ValueError("ingestion_mode must be 'range' or 'last_n_days'")
        
        if self.model_type not in ["global_direct", "per_horizon", "legacy"]:
            raise ValueError("model_type must be 'global_direct', 'per_horizon', or 'legacy'")
        
        if self.ingestion_mode == "range":
            if not self.ingestion_from or not self.ingestion_to:
                raise ValueError("ingestion_from and ingestion_to required for 'range' mode")


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file and environment variables.
    
    Args:
        config_path: Path to config.yaml file. If None, looks for config.yaml in project root.
    
    Returns:
        Immutable Config object with all settings.
    """
    # Load environment variables from .env file
    load_dotenv()
    
    # Determine config file path
    if config_path is None:
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config.yaml"
    
    # Load YAML configuration
    config_dict = {}
    if Path(config_path).exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f) or {}
    
    # Override with environment variables
    env_overrides = {
        'data_dir': os.getenv('DATA_DIR'),
        'reports_dir': os.getenv('REPORTS_DIR'),
        'logs_dir': os.getenv('LOGS_DIR'),
        'ingestion_mode': os.getenv('INGESTION_MODE'),
        'ingestion_from': os.getenv('INGESTION_FROM'),
        'ingestion_to': os.getenv('INGESTION_TO'),
        'ingestion_last_n_days': os.getenv('INGESTION_LAST_N_DAYS'),
        'http_timeout_seconds': os.getenv('HTTP_TIMEOUT_SECONDS'),
        'http_max_retries': os.getenv('HTTP_MAX_RETRIES'),
        'ree_api_base': os.getenv('REE_API_BASE'),
        'weather_api_base': os.getenv('WEATHER_API_BASE'),
        'use_mock_data': os.getenv('USE_MOCK_DATA'),
        'weather_latitude': os.getenv('WEATHER_LATITUDE'),
        'weather_longitude': os.getenv('WEATHER_LONGITUDE'),
        'log_level': os.getenv('LOG_LEVEL'),
        'fourier_daily_k': os.getenv('FOURIER_DAILY_K'),
        'fourier_weekly_k': os.getenv('FOURIER_WEEKLY_K'),
        'lags_demand_short': os.getenv('LAGS_DEMAND_SHORT'),
        'lags_demand_daily': os.getenv('LAGS_DEMAND_DAILY'),
        'lags_temp': os.getenv('LAGS_TEMP'),
        'lags_humidity': os.getenv('LAGS_HUMIDITY'),
        'lags_wind_speed': os.getenv('LAGS_WIND_SPEED'),
        'train_horizons': os.getenv('TRAIN_HORIZONS'),
        'train_validation_scheme': os.getenv('TRAIN_VALIDATION_SCHEME'),
        'train_validation_folds': os.getenv('TRAIN_VALIDATION_FOLDS'),
        'train_metric_primary': os.getenv('TRAIN_METRIC_PRIMARY'),
        'tuning_enabled': os.getenv('TUNING_ENABLED'),
        'tuning_trials': os.getenv('TUNING_TRIALS'),
        'model_early_stopping_rounds': os.getenv('MODEL_EARLY_STOPPING_ROUNDS'),
        'num_leaves': os.getenv('NUM_LEAVES'),
        'learning_rate': os.getenv('LEARNING_RATE'),
        'n_estimators': os.getenv('N_ESTIMATORS'),
        'max_depth': os.getenv('MAX_DEPTH'),
        'min_child_samples': os.getenv('MIN_CHILD_SAMPLES'),
        'subsample': os.getenv('SUBSAMPLE'),
        'colsample_bytree': os.getenv('COLSAMPLE_BYTREE'),
        'reg_alpha': os.getenv('REG_ALPHA'),
        'reg_lambda': os.getenv('REG_LAMBDA'),
        'scoring_models_in': os.getenv('SCORING_MODELS_IN'),
        'scoring_features_in': os.getenv('SCORING_FEATURES_IN'),
        'scoring_forecasts_out': os.getenv('SCORING_FORECASTS_OUT'),
        'scoring_reports_out': os.getenv('SCORING_REPORTS_OUT'),
        'scoring_as_of': os.getenv('SCORING_AS_OF'),
        'scoring_forecast_horizon': os.getenv('SCORING_FORECAST_HORIZON'),
        'scoring_evaluation_window': os.getenv('SCORING_EVALUATION_WINDOW'),
        'scoring_evaluation_metrics': os.getenv('SCORING_EVALUATION_METRICS'),
        'dashboard_forecasts_in': os.getenv('DASHBOARD_FORECASTS_IN'),
        'dashboard_reports_in': os.getenv('DASHBOARD_REPORTS_IN'),
        'dashboard_refresh_interval': os.getenv('DASHBOARD_REFRESH_INTERVAL'),
        'dashboard_history_length': os.getenv('DASHBOARD_HISTORY_LENGTH'),
        'dashboard_pages': os.getenv('DASHBOARD_PAGES'),
    }
    
    # Filter out None values and convert types
    env_overrides = {k: v for k, v in env_overrides.items() if v is not None}
    
    # Convert numeric environment variables
    if 'ingestion_last_n_days' in env_overrides:
        env_overrides['ingestion_last_n_days'] = int(env_overrides['ingestion_last_n_days'])
    if 'http_timeout_seconds' in env_overrides:
        env_overrides['http_timeout_seconds'] = int(env_overrides['http_timeout_seconds'])
    if 'http_max_retries' in env_overrides:
        env_overrides['http_max_retries'] = int(env_overrides['http_max_retries'])
    if 'weather_latitude' in env_overrides:
        env_overrides['weather_latitude'] = float(env_overrides['weather_latitude'])
    if 'weather_longitude' in env_overrides:
        env_overrides['weather_longitude'] = float(env_overrides['weather_longitude'])
    if 'fourier_daily_k' in env_overrides:
        env_overrides['fourier_daily_k'] = int(env_overrides['fourier_daily_k'])
    if 'fourier_weekly_k' in env_overrides:
        env_overrides['fourier_weekly_k'] = int(env_overrides['fourier_weekly_k'])
    
    # Convert boolean environment variables
    if 'use_mock_data' in env_overrides:
        env_overrides['use_mock_data'] = env_overrides['use_mock_data'].lower() in ('true', '1', 'yes')
    
    # Convert list environment variables (comma-separated strings)
    list_params = ['lags_demand_short', 'lags_demand_daily', 'lags_temp', 'lags_humidity', 'lags_wind_speed', 'train_horizons']
    for param in list_params:
        if param in env_overrides:
            # Convert comma-separated string to list of integers
            env_overrides[param] = [int(x.strip()) for x in env_overrides[param].split(',')]
    
    # Convert additional numeric environment variables
    if 'train_validation_folds' in env_overrides:
        env_overrides['train_validation_folds'] = int(env_overrides['train_validation_folds'])
    if 'tuning_trials' in env_overrides:
        env_overrides['tuning_trials'] = int(env_overrides['tuning_trials'])
    if 'model_early_stopping_rounds' in env_overrides:
        env_overrides['model_early_stopping_rounds'] = int(env_overrides['model_early_stopping_rounds'])
    
    # Convert additional boolean environment variables
    if 'tuning_enabled' in env_overrides:
        env_overrides['tuning_enabled'] = env_overrides['tuning_enabled'].lower() in ('true', '1', 'yes')
    
    # Convert LightGBM hyperparameter environment variables
    if 'num_leaves' in env_overrides:
        env_overrides['num_leaves'] = int(env_overrides['num_leaves'])
    if 'learning_rate' in env_overrides:
        env_overrides['learning_rate'] = float(env_overrides['learning_rate'])
    if 'n_estimators' in env_overrides:
        env_overrides['n_estimators'] = int(env_overrides['n_estimators'])
    if 'max_depth' in env_overrides:
        env_overrides['max_depth'] = int(env_overrides['max_depth'])
    if 'min_child_samples' in env_overrides:
        env_overrides['min_child_samples'] = int(env_overrides['min_child_samples'])
    if 'subsample' in env_overrides:
        env_overrides['subsample'] = float(env_overrides['subsample'])
    if 'colsample_bytree' in env_overrides:
        env_overrides['colsample_bytree'] = float(env_overrides['colsample_bytree'])
    if 'reg_alpha' in env_overrides:
        env_overrides['reg_alpha'] = float(env_overrides['reg_alpha'])
    if 'reg_lambda' in env_overrides:
        env_overrides['reg_lambda'] = float(env_overrides['reg_lambda'])
    
    # Convert scoring environment variables
    if 'scoring_forecast_horizon' in env_overrides:
        env_overrides['scoring_forecast_horizon'] = int(env_overrides['scoring_forecast_horizon'])
    if 'scoring_evaluation_window' in env_overrides:
        env_overrides['scoring_evaluation_window'] = int(env_overrides['scoring_evaluation_window'])
    if 'scoring_evaluation_metrics' in env_overrides:
        # Convert comma-separated string to list
        env_overrides['scoring_evaluation_metrics'] = [x.strip() for x in env_overrides['scoring_evaluation_metrics'].split(',')]
    
    # Convert dashboard environment variables
    if 'dashboard_refresh_interval' in env_overrides:
        env_overrides['dashboard_refresh_interval'] = int(env_overrides['dashboard_refresh_interval'])
    if 'dashboard_history_length' in env_overrides:
        env_overrides['dashboard_history_length'] = int(env_overrides['dashboard_history_length'])
    if 'dashboard_pages' in env_overrides:
        # Convert comma-separated string to list
        env_overrides['dashboard_pages'] = [x.strip() for x in env_overrides['dashboard_pages'].split(',')]
    
    # Merge configurations (env overrides YAML)
    merged_config = {**config_dict, **env_overrides}
    
    # Create and return immutable config object
    return Config(**merged_config)


# Global config instance
config = load_config()
