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
    
    # Feature Engineering settings
    fourier_daily_k: int
    fourier_weekly_k: int
    lags_demand_short: list
    lags_demand_daily: list
    lags_temp: list
    lags_humidity: list
    lags_wind_speed: list
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.ingestion_mode not in ["range", "last_n_days"]:
            raise ValueError("ingestion_mode must be 'range' or 'last_n_days'")
        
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
    list_params = ['lags_demand_short', 'lags_demand_daily', 'lags_temp', 'lags_humidity', 'lags_wind_speed']
    for param in list_params:
        if param in env_overrides:
            # Convert comma-separated string to list of integers
            env_overrides[param] = [int(x.strip()) for x in env_overrides[param].split(',')]
    
    # Merge configurations (env overrides YAML)
    merged_config = {**config_dict, **env_overrides}
    
    # Create and return immutable config object
    return Config(**merged_config)


# Global config instance
config = load_config()
