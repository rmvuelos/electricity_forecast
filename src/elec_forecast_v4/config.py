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
    data_dir: str = "data"
    reports_dir: str = "reports"
    logs_dir: str = "logs"
    
    # Ingestion settings
    ingestion_mode: str = "last_n_days"  # "range" | "last_n_days"
    ingestion_from: Optional[str] = None  # Start date (YYYY-MM-DD)
    ingestion_to: Optional[str] = None    # End date (YYYY-MM-DD)
    ingestion_last_n_days: int = 30
    
    # HTTP settings
    http_timeout_seconds: int = 30
    http_max_retries: int = 3
    
    # API endpoints (constants)
    ree_api_base: str = "https://api.esios.ree.es/indicators"
    weather_api_base: str = "https://api.open-meteo.com/v1/forecast"
    
    # Fallback: Use mock data if API is unavailable
    use_mock_data: bool = False
    
    # Weather API location (Madrid, Spain)
    weather_latitude: float = 40.4168
    weather_longitude: float = -3.7038
    
    # Logging
    log_level: str = "INFO"
    
    # Feature Engineering settings
    fourier_daily_k: int = 3
    fourier_weekly_k: int = 1
    lags_demand_short: list = field(default_factory=lambda: [1, 3, 6, 12])
    lags_demand_daily: list = field(default_factory=lambda: [24, 48])
    lags_temp: list = field(default_factory=lambda: [3, 24])
    lags_humidity: list = field(default_factory=lambda: [3])
    lags_wind_speed: list = field(default_factory=lambda: [20])
    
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
        'log_level': os.getenv('LOG_LEVEL'),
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
    
    # Merge configurations (env overrides YAML)
    merged_config = {**config_dict, **env_overrides}
    
    # Create and return immutable config object
    return Config(**merged_config)


# Global config instance
config = load_config()
