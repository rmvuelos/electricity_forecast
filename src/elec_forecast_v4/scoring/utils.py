"""
Scoring Utilities

Utility functions for formatting, validation, and common operations.
"""

import logging
from typing import Any, Optional, Union
import numpy as np
from pathlib import Path
import json
from datetime import datetime


def format_metric(value: Optional[Union[float, int]], format_spec: str = ".0f") -> str:
    """
    Safely format a metric value with proper handling of None/NaN.
    
    Args:
        value: The value to format
        format_spec: Format specification (e.g., ".0f", ".1f", ".2f")
        
    Returns:
        Formatted string or "N/A" if value is None/NaN
    """
    if value is None or np.isnan(value):
        return "N/A"
    
    try:
        return f"{value:{format_spec}}"
    except (ValueError, TypeError):
        return "N/A"


def safe_float_format(value: Optional[Union[float, int]], format_spec: str = ".1f") -> str:
    """
    Safely format a float value for display.
    
    Args:
        value: The value to format
        format_spec: Format specification
        
    Returns:
        Formatted string or "N/A" if value is None/NaN
    """
    return format_metric(value, format_spec)


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """
    Setup a logger with consistent configuration.
    
    Args:
        name: Logger name
        level: Logging level
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Only add handler if none exists
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


def create_run_directory(base_dir: Path, run_id: str) -> Path:
    """
    Create a run-specific directory for artifacts.
    
    Args:
        base_dir: Base directory for runs
        run_id: Unique run identifier
        
    Returns:
        Path to the run directory
    """
    run_dir = base_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json_artifact(data: dict, filepath: Path, logger: logging.Logger) -> None:
    """
    Save JSON artifact with error handling.
    
    Args:
        data: Data to save
        filepath: Path to save the file
        logger: Logger for error reporting
    """
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        logger.info(f"Saved JSON artifact: {filepath}")
    except Exception as e:
        logger.error(f"Failed to save JSON artifact {filepath}: {e}")
        raise


def load_json_artifact(filepath: Path, logger: logging.Logger) -> dict:
    """
    Load JSON artifact with error handling.
    
    Args:
        filepath: Path to the JSON file
        logger: Logger for error reporting
        
    Returns:
        Loaded data
    """
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        logger.info(f"Loaded JSON artifact: {filepath}")
        return data
    except Exception as e:
        logger.error(f"Failed to load JSON artifact {filepath}: {e}")
        raise


def calculate_improvement_percentage(model_metric: float, baseline_metric: float) -> Optional[float]:
    """
    Calculate improvement percentage vs baseline.
    
    Args:
        model_metric: Model performance metric
        baseline_metric: Baseline performance metric
        
    Returns:
        Improvement percentage or None if calculation not possible
    """
    if np.isnan(baseline_metric) or baseline_metric == 0:
        return None
    
    return (baseline_metric - model_metric) / baseline_metric * 100
