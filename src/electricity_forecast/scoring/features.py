"""
Scoring Feature Engineering

Consolidated feature engineering for both forecast generation and evaluation.
Uses the same FeatureEngineer from the main module to prevent training/serving skew.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
import logging

from ..feature_engineering import FeatureEngineer


class ScoringFeatureEngineer:
    """Feature engineering specifically for scoring operations."""
    
    def __init__(self, logger: logging.Logger):
        self.feature_engineer = FeatureEngineer()
        self.logger = logger
    
    def create_forecast_features_vectorized(self, 
                                         raw_data: Dict[str, pd.DataFrame],
                                         forecast_horizon: int) -> pd.DataFrame:
        """
        Create features for all forecast timestamps in a vectorized manner.
        
        Args:
            raw_data: Dictionary with 'demand' and 'weather' DataFrames
            forecast_horizon: Number of hours to forecast
            
        Returns:
            DataFrame with features for all forecast timestamps
        """
        self.logger.info(f"Creating vectorized features for {forecast_horizon} forecast hours")
        
        # Get latest data timestamp
        latest_demand = raw_data['demand']['timestamp'].max()
        
        # Generate future timestamps for forecast
        forecast_start = latest_demand + timedelta(hours=1)
        forecast_timestamps = pd.date_range(
            start=forecast_start,
            periods=forecast_horizon,
            freq='H'
        )
        
        # Get latest values for lag features
        latest_demand_val = raw_data['demand']['demand_mw'].iloc[-1]
        latest_temp = raw_data['weather']['temperature_celsius'].iloc[-1]
        latest_humidity = raw_data['weather']['humidity_percent'].iloc[-1]
        latest_wind_speed = raw_data['weather']['wind_speed_kmh'].iloc[-1]
        latest_wind_direction = raw_data['weather']['wind_direction_degrees'].iloc[-1]
        
        # Create base DataFrame with timestamps and horizons
        forecast_features = pd.DataFrame({
            'timestamp': forecast_timestamps,
            'horizon': range(1, forecast_horizon + 1)
        })
        
        # Add calendar features (vectorized)
        forecast_features['calendar_day_of_week'] = forecast_features['timestamp'].dt.dayofweek
        forecast_features['calendar_is_weekend'] = forecast_features['calendar_day_of_week'].isin([5, 6]).astype(int)
        forecast_features['calendar_hour'] = forecast_features['timestamp'].dt.hour
        forecast_features['calendar_is_peak'] = forecast_features['calendar_hour'].between(8, 20).astype(int)
        
        # Add Fourier features (vectorized)
        hour = forecast_features['calendar_hour']
        forecast_features['fourier_daily_sin24_k1'] = np.sin(2 * np.pi * 1 * hour / 24)
        forecast_features['fourier_daily_cos24_k1'] = np.cos(2 * np.pi * 1 * hour / 24)
        forecast_features['fourier_daily_sin24_k2'] = np.sin(2 * np.pi * 2 * hour / 24)
        forecast_features['fourier_daily_cos24_k2'] = np.cos(2 * np.pi * 2 * hour / 24)
        forecast_features['fourier_daily_sin24_k3'] = np.sin(2 * np.pi * 3 * hour / 24)
        forecast_features['fourier_daily_cos24_k3'] = np.cos(2 * np.pi * 3 * hour / 24)
        
        hour_of_week = forecast_features['calendar_day_of_week'] * 24 + hour
        forecast_features['fourier_weekly_sin168_k1'] = np.sin(2 * np.pi * 1 * hour_of_week / 168)
        forecast_features['fourier_weekly_cos168_k1'] = np.cos(2 * np.pi * 1 * hour_of_week / 168)
        
        # Add Fourier x peak interaction features (vectorized)
        peak = forecast_features['calendar_is_peak']
        forecast_features['fourier_daily_x_peak_sin24_k1'] = forecast_features['fourier_daily_sin24_k1'] * peak
        forecast_features['fourier_daily_x_peak_cos24_k1'] = forecast_features['fourier_daily_cos24_k1'] * peak
        forecast_features['fourier_daily_x_peak_sin24_k2'] = forecast_features['fourier_daily_sin24_k2'] * peak
        forecast_features['fourier_daily_x_peak_cos24_k2'] = forecast_features['fourier_daily_cos24_k2'] * peak
        forecast_features['fourier_daily_x_peak_sin24_k3'] = forecast_features['fourier_daily_sin24_k3'] * peak
        forecast_features['fourier_daily_x_peak_cos24_k3'] = forecast_features['fourier_daily_cos24_k3'] * peak
        
        # Add weather features (using latest values)
        forecast_features['temperature_celsius'] = latest_temp
        forecast_features['humidity_percent'] = latest_humidity
        forecast_features['precipitation_mm'] = 0  # Default value
        forecast_features['wind_speed_kmh'] = latest_wind_speed
        forecast_features['wind_direction_degrees'] = latest_wind_direction
        
        # Add demand lag features (using latest demand value)
        forecast_features['demand_lag_short_1h'] = latest_demand_val
        forecast_features['demand_lag_short_3h'] = latest_demand_val
        forecast_features['demand_lag_short_6h'] = latest_demand_val
        forecast_features['demand_lag_short_12h'] = latest_demand_val
        forecast_features['demand_lag_daily_24h'] = latest_demand_val
        forecast_features['demand_lag_daily_48h'] = latest_demand_val
        forecast_features['demand_roll_24h_mean'] = latest_demand_val
        forecast_features['demand_roll_24h_std'] = 0  # Simplified
        
        # Add weather features (using latest values)
        forecast_features['weather_now_temp'] = latest_temp
        forecast_features['weather_now_humidity'] = latest_humidity
        forecast_features['weather_now_wind_speed'] = latest_wind_speed
        forecast_features['weather_lag_temp_3h'] = latest_temp
        forecast_features['weather_lag_temp_24h'] = latest_temp
        forecast_features['weather_lag_humidity_3h'] = latest_humidity
        forecast_features['weather_lag_wind_speed_20h'] = latest_wind_speed
        forecast_features['weather_thresholds_temp_above_30'] = (latest_temp > 30).astype(int)
        forecast_features['interactions_temp_x_humidity'] = latest_temp * latest_humidity
        
        self.logger.info(f"Created {len(forecast_features)} forecast feature rows")
        return forecast_features
    
    def _create_features_for_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features for a given dataset using the same logic as the main FeatureEngineer.
        
        Args:
            df: Input DataFrame with timestamp, demand_mw, and weather columns
            
        Returns:
            DataFrame with all features
        """
        df = df.copy()
        
        # Add missing columns if they don't exist
        if 'precipitation_mm' not in df.columns:
            df['precipitation_mm'] = 0
        
        # Add calendar features
        df['calendar_day_of_week'] = df['timestamp'].dt.dayofweek
        df['calendar_is_weekend'] = df['calendar_day_of_week'].isin([5, 6]).astype(int)
        df['calendar_hour'] = df['timestamp'].dt.hour
        df['calendar_is_peak'] = df['calendar_hour'].between(8, 20).astype(int)
        
        # Add Fourier features
        df['fourier_daily_sin24_k1'] = np.sin(2 * np.pi * 1 * df['calendar_hour'] / 24)
        df['fourier_daily_cos24_k1'] = np.cos(2 * np.pi * 1 * df['calendar_hour'] / 24)
        df['fourier_daily_sin24_k2'] = np.sin(2 * np.pi * 2 * df['calendar_hour'] / 24)
        df['fourier_daily_cos24_k2'] = np.cos(2 * np.pi * 2 * df['calendar_hour'] / 24)
        df['fourier_daily_sin24_k3'] = np.sin(2 * np.pi * 3 * df['calendar_hour'] / 24)
        df['fourier_daily_cos24_k3'] = np.cos(2 * np.pi * 3 * df['calendar_hour'] / 24)
        
        hour_of_week = df['calendar_day_of_week'] * 24 + df['calendar_hour']
        df['fourier_weekly_sin168_k1'] = np.sin(2 * np.pi * 1 * hour_of_week / 168)
        df['fourier_weekly_cos168_k1'] = np.cos(2 * np.pi * 1 * hour_of_week / 168)
        
        # Add Fourier x peak interaction features
        df['fourier_daily_x_peak_sin24_k1'] = df['fourier_daily_sin24_k1'] * df['calendar_is_peak']
        df['fourier_daily_x_peak_cos24_k1'] = df['fourier_daily_cos24_k1'] * df['calendar_is_peak']
        df['fourier_daily_x_peak_sin24_k2'] = df['fourier_daily_sin24_k2'] * df['calendar_is_peak']
        df['fourier_daily_x_peak_cos24_k2'] = df['fourier_daily_cos24_k2'] * df['calendar_is_peak']
        df['fourier_daily_x_peak_sin24_k3'] = df['fourier_daily_sin24_k3'] * df['calendar_is_peak']
        df['fourier_daily_x_peak_cos24_k3'] = df['fourier_daily_cos24_k3'] * df['calendar_is_peak']
        
        # Add demand lag features
        df['demand_lag_short_1h'] = df['demand_mw'].shift(1)
        df['demand_lag_short_3h'] = df['demand_mw'].shift(3)
        df['demand_lag_short_6h'] = df['demand_mw'].shift(6)
        df['demand_lag_short_12h'] = df['demand_mw'].shift(12)
        df['demand_lag_daily_24h'] = df['demand_mw'].shift(24)
        df['demand_lag_daily_48h'] = df['demand_mw'].shift(48)
        
        # Add rolling features
        df['demand_roll_24h_mean'] = df['demand_mw'].rolling(24).mean()
        df['demand_roll_24h_std'] = df['demand_mw'].rolling(24).std()
        
        # Add weather features
        df['weather_now_temp'] = df['temperature_celsius']
        df['weather_now_humidity'] = df['humidity_percent']
        df['weather_now_wind_speed'] = df['wind_speed_kmh']
        
        df['weather_lag_temp_3h'] = df['temperature_celsius'].shift(3)
        df['weather_lag_temp_24h'] = df['temperature_celsius'].shift(24)
        df['weather_lag_humidity_3h'] = df['humidity_percent'].shift(3)
        df['weather_lag_wind_speed_20h'] = df['wind_speed_kmh'].shift(20)
        
        df['weather_thresholds_temp_above_30'] = (df['temperature_celsius'] > 30).astype(int)
        df['interactions_temp_x_humidity'] = df['temperature_celsius'] * df['humidity_percent']
        
        return df
    
    def create_evaluation_features(self, 
                                  demand_df: pd.DataFrame, 
                                  weather_df: pd.DataFrame,
                                  forecast_horizon: int) -> pd.DataFrame:
        """
        Create features for evaluation period using the same logic as training.
        
        Args:
            demand_df: Demand data for evaluation period
            weather_df: Weather data for evaluation period
            forecast_horizon: Number of forecast horizons to evaluate
            
        Returns:
            DataFrame with features for evaluation
        """
        self.logger.info("Creating evaluation features")
        
        # Merge demand and weather data
        merged_data = pd.merge(demand_df, weather_df, on='timestamp', how='left')
        
        # Create features using the same logic as the main FeatureEngineer
        features = self._create_features_for_data(merged_data)
        
        # Create horizon-expanded dataset
        horizons = range(1, forecast_horizon + 1)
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
        
        result = pd.concat(expanded_features, ignore_index=True)
        self.logger.info(f"Created {len(result)} evaluation feature rows")
        return result
    
    def _create_features_for_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features for a given dataset using the main FeatureEngineer.
        
        Args:
            df: Input DataFrame with timestamp, demand_mw, and weather columns
            
        Returns:
            DataFrame with all features
        """
        # Add missing columns if they don't exist
        if 'precipitation_mm' not in df.columns:
            df['precipitation_mm'] = 0
        
        # Add calendar features
        df['calendar_day_of_week'] = df['timestamp'].dt.dayofweek
        df['calendar_is_weekend'] = df['calendar_day_of_week'].isin([5, 6]).astype(int)
        df['calendar_hour'] = df['timestamp'].dt.hour
        df['calendar_is_peak'] = df['calendar_hour'].between(8, 20).astype(int)
        
        # Add Fourier features
        df['fourier_daily_sin24_k1'] = np.sin(2 * np.pi * 1 * df['calendar_hour'] / 24)
        df['fourier_daily_cos24_k1'] = np.cos(2 * np.pi * 1 * df['calendar_hour'] / 24)
        df['fourier_daily_sin24_k2'] = np.sin(2 * np.pi * 2 * df['calendar_hour'] / 24)
        df['fourier_daily_cos24_k2'] = np.cos(2 * np.pi * 2 * df['calendar_hour'] / 24)
        df['fourier_daily_sin24_k3'] = np.sin(2 * np.pi * 3 * df['calendar_hour'] / 24)
        df['fourier_daily_cos24_k3'] = np.cos(2 * np.pi * 3 * df['calendar_hour'] / 24)
        
        hour_of_week = df['calendar_day_of_week'] * 24 + df['calendar_hour']
        df['fourier_weekly_sin168_k1'] = np.sin(2 * np.pi * 1 * hour_of_week / 168)
        df['fourier_weekly_cos168_k1'] = np.cos(2 * np.pi * 1 * hour_of_week / 168)
        
        # Add Fourier x peak interaction features
        df['fourier_daily_x_peak_sin24_k1'] = df['fourier_daily_sin24_k1'] * df['calendar_is_peak']
        df['fourier_daily_x_peak_cos24_k1'] = df['fourier_daily_cos24_k1'] * df['calendar_is_peak']
        df['fourier_daily_x_peak_sin24_k2'] = df['fourier_daily_sin24_k2'] * df['calendar_is_peak']
        df['fourier_daily_x_peak_cos24_k2'] = df['fourier_daily_cos24_k2'] * df['calendar_is_peak']
        df['fourier_daily_x_peak_sin24_k3'] = df['fourier_daily_sin24_k3'] * df['calendar_is_peak']
        df['fourier_daily_x_peak_cos24_k3'] = df['fourier_daily_cos24_k3'] * df['calendar_is_peak']
        
        # Add demand lag features
        df['demand_lag_short_1h'] = df['demand_mw'].shift(1)
        df['demand_lag_short_3h'] = df['demand_mw'].shift(3)
        df['demand_lag_short_6h'] = df['demand_mw'].shift(6)
        df['demand_lag_short_12h'] = df['demand_mw'].shift(12)
        df['demand_lag_daily_24h'] = df['demand_mw'].shift(24)
        df['demand_lag_daily_48h'] = df['demand_mw'].shift(48)
        
        # Add rolling features
        df['demand_roll_24h_mean'] = df['demand_mw'].rolling(24).mean()
        df['demand_roll_24h_std'] = df['demand_mw'].rolling(24).std()
        
        # Add weather features
        df['weather_now_temp'] = df['temperature_celsius']
        df['weather_now_humidity'] = df['humidity_percent']
        df['weather_now_wind_speed'] = df['wind_speed_kmh']
        
        df['weather_lag_temp_3h'] = df['temperature_celsius'].shift(3)
        df['weather_lag_temp_24h'] = df['temperature_celsius'].shift(24)
        df['weather_lag_humidity_3h'] = df['humidity_percent'].shift(3)
        df['weather_lag_wind_speed_20h'] = df['wind_speed_kmh'].shift(20)
        
        df['weather_thresholds_temp_above_30'] = (df['temperature_celsius'] > 30).astype(int)
        df['interactions_temp_x_humidity'] = df['temperature_celsius'] * df['humidity_percent']
        
        return df
