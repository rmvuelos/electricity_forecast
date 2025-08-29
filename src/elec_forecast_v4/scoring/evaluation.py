"""
Scoring Evaluation

Pure functions for evaluating model performance and calculating metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Union
from datetime import datetime, timedelta
import logging
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .utils import calculate_improvement_percentage


def evaluate_model_performance(predictions: Union[np.ndarray, List[float]], 
                             actuals: np.ndarray,
                             horizons: np.ndarray,
                             evaluation_metrics: List[str]) -> Tuple[Dict[str, float], Dict[int, Dict[str, float]]]:
    """
    Evaluate model performance across all horizons.
    
    Args:
        predictions: Model predictions (numpy array or list)
        actuals: Actual values
        horizons: Horizon values for each prediction
        evaluation_metrics: List of metrics to calculate
        
    Returns:
        Tuple of (overall_metrics, horizon_metrics)
    """
    # Convert predictions to numpy array if it's a list
    if isinstance(predictions, list):
        predictions = np.array(predictions)
    
    # Overall metrics
    overall_metrics = {}
    if 'mae' in evaluation_metrics:
        overall_metrics['mae'] = mean_absolute_error(actuals, predictions)
    if 'rmse' in evaluation_metrics:
        overall_metrics['rmse'] = np.sqrt(mean_squared_error(actuals, predictions))
    
    # Metrics by horizon
    horizon_metrics = {}
    for horizon in np.unique(horizons):
        horizon_mask = horizons == horizon
        y_true_horizon = actuals[horizon_mask]
        y_pred_horizon = predictions[horizon_mask]
        
        horizon_metrics[horizon] = {}
        if 'mae' in evaluation_metrics:
            horizon_metrics[horizon]['mae'] = mean_absolute_error(y_true_horizon, y_pred_horizon)
        if 'rmse' in evaluation_metrics:
            horizon_metrics[horizon]['rmse'] = np.sqrt(mean_squared_error(y_true_horizon, y_pred_horizon))
    
    return overall_metrics, horizon_metrics


def calculate_baseline_metrics(demand_df: pd.DataFrame, forecast_horizon: int) -> Dict[str, float]:
    """
    Calculate baseline metrics (naive and seasonal-naive).
    
    Args:
        demand_df: Demand data sorted by timestamp
        forecast_horizon: Number of forecast horizons
        
    Returns:
        Dictionary with baseline metrics
    """
    # Sort by timestamp
    demand_df = demand_df.sort_values('timestamp').reset_index(drop=True)
    
    # Naive baseline: use current value as prediction
    naive_errors = []
    seasonal_naive_errors = []
    
    for i in range(1, min(forecast_horizon + 1, len(demand_df))):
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


def create_residuals_dataframe(timestamps: pd.Series,
                             horizons: pd.Series,
                             actuals: np.ndarray,
                             predictions: np.ndarray,
                             features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a comprehensive residuals dataframe for analysis.
    
    Args:
        timestamps: Timestamp series
        horizons: Horizon series
        actuals: Actual values
        predictions: Predicted values
        features_df: Features dataframe for additional context
        
    Returns:
        DataFrame with residuals and context
    """
    residuals_df = pd.DataFrame({
        'timestamp': timestamps,
        'horizon': horizons,
        'y_true': actuals,
        'y_hat': predictions,
        'residual': actuals - predictions,
        'abs_error': np.abs(actuals - predictions),
        'squared_error': (actuals - predictions) ** 2
    })
    
    # Add context features if available
    context_features = ['temperature_celsius', 'humidity_percent', 'calendar_hour', 'calendar_is_weekend']
    for feature in context_features:
        if feature in features_df.columns:
            residuals_df[feature] = features_df[feature].values
    
    return residuals_df


def calculate_improvement_metrics(model_metrics: Dict[str, float], 
                                baseline_metrics: Dict[str, float]) -> Dict[str, float]:
    """
    Calculate improvement metrics vs baselines.
    
    Args:
        model_metrics: Model performance metrics
        baseline_metrics: Baseline performance metrics
        
    Returns:
        Dictionary with improvement percentages
    """
    improvements = {}
    
    if 'mae' in model_metrics:
        model_mae = model_metrics['mae']
        
        # vs Naive baseline
        if 'naive_mae' in baseline_metrics:
            naive_mae = baseline_metrics['naive_mae']
            improvement = calculate_improvement_percentage(model_mae, naive_mae)
            if improvement is not None:
                improvements['improvement_vs_naive'] = improvement
        
        # vs Seasonal Naive baseline
        if 'seasonal_naive_mae' in baseline_metrics:
            seasonal_naive_mae = baseline_metrics['seasonal_naive_mae']
            improvement = calculate_improvement_percentage(model_mae, seasonal_naive_mae)
            if improvement is not None:
                improvements['improvement_vs_seasonal_naive'] = improvement
    
    return improvements


def prepare_evaluation_data(demand_df: pd.DataFrame,
                          weather_df: pd.DataFrame,
                          evaluation_window: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare data for evaluation by filtering to the evaluation window.
    
    Args:
        demand_df: Full demand dataframe
        weather_df: Full weather dataframe
        evaluation_window: Number of hours to evaluate
        
    Returns:
        Tuple of (filtered_demand_df, filtered_weather_df)
    """
    # Get evaluation period
    latest_timestamp = demand_df['timestamp'].max()
    evaluation_start = latest_timestamp - timedelta(hours=evaluation_window)
    
    # Filter data for evaluation period
    eval_demand = demand_df[
        demand_df['timestamp'] >= evaluation_start
    ].copy()
    eval_weather = weather_df[
        weather_df['timestamp'] >= evaluation_start
    ].copy()
    
    return eval_demand, eval_weather
