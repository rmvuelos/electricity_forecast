"""
Feature Engineering Module

Creates a lean, curated feature set for 72-hour hourly forecasts, grounded in EDA/EDA2/EDA2b insights.
Features include calendar features, Fourier terms, lag features, weather features, and interactions.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime

from .config import config


class FeatureRegistry:
    """Registry to track and organize all features by group."""
    
    def __init__(self):
        self.features = {}
        self.groups = {}
    
    def add_feature(self, name: str, group: str, description: str = ""):
        """Add a feature to the registry."""
        if group not in self.groups:
            self.groups[group] = []
        
        self.features[name] = {
            'group': group,
            'description': description,
            'created_at': datetime.now().isoformat()
        }
        self.groups[group].append(name)
    
    def get_features_by_group(self) -> Dict[str, List[str]]:
        """Get features organized by group."""
        return self.groups
    
    def get_feature_info(self, name: str) -> Dict[str, Any]:
        """Get information about a specific feature."""
        return self.features.get(name, {})
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert registry to dictionary for JSON export."""
        return {
            'features': self.features,
            'groups': self.groups,
            'summary': {
                'total_features': len(self.features),
                'total_groups': len(self.groups),
                'features_per_group': {group: len(features) for group, features in self.groups.items()}
            }
        }


class FeatureEngineer:
    """Engineers features for electricity demand forecasting."""
    
    def __init__(self):
        self.registry = FeatureRegistry()
        self.data_in_dir = Path(config.data_dir)
        self.data_out_dir = Path(config.data_dir).parent / "processed"
        self.reports_dir = Path(config.reports_dir)
        
        # Create output directories
        self.data_out_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
    
    def engineer_features(self) -> pd.DataFrame:
        """
        Main method to engineer all features.
        
        Returns:
            DataFrame with all engineered features
        """
        # Load raw data
        df = self._load_and_merge_data()
        
        # Engineer features by group
        df = self._add_calendar_features(df)
        df = self._add_fourier_features(df)
        df = self._add_demand_lag_features(df)
        df = self._add_weather_features(df)
        df = self._add_interaction_features(df)
        
        # Sort by timestamp and reset index
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        return df
    
    def _load_and_merge_data(self) -> pd.DataFrame:
        """Load and merge REE and weather data."""
        # Load REE data
        ree_path = self.data_in_dir / "ree.parquet"
        weather_path = self.data_in_dir / "weather.parquet"
        
        if not ree_path.exists():
            raise FileNotFoundError(f"REE data not found at {ree_path}")
        if not weather_path.exists():
            raise FileNotFoundError(f"Weather data not found at {weather_path}")
        
        ree_df = pd.read_parquet(ree_path)
        weather_df = pd.read_parquet(weather_path)
        
        # Merge on timestamp
        df = pd.merge(ree_df, weather_df, on='timestamp', how='inner')
        
        return df
    
    def _add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add calendar-based features."""
        df = df.copy()
        
        # Day of week (0=Monday, 6=Sunday)
        df['calendar_day_of_week'] = df['timestamp'].dt.dayofweek
        self.registry.add_feature('calendar_day_of_week', 'calendar', 'Day of week (0=Monday, 6=Sunday)')
        
        # Is weekend
        df['calendar_is_weekend'] = df['calendar_day_of_week'].isin([5, 6]).astype(int)
        self.registry.add_feature('calendar_is_weekend', 'calendar', 'Weekend indicator (1=weekend, 0=weekday)')
        
        # Hour of day
        df['calendar_hour'] = df['timestamp'].dt.hour
        self.registry.add_feature('calendar_hour', 'calendar', 'Hour of day (0-23)')
        
        # Is peak hour (8-20)
        df['calendar_is_peak'] = df['calendar_hour'].between(8, 20).astype(int)
        self.registry.add_feature('calendar_is_peak', 'calendar', 'Peak hour indicator (8-20)')
        
        return df
    
    def _add_fourier_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Fourier features for seasonality."""
        df = df.copy()
        
        # Daily Fourier features (P=24, K=3)
        daily_k = getattr(config, 'fourier_daily_k', 3)
        for k in range(1, daily_k + 1):
            # Daily sine terms
            df[f'fourier_daily_sin24_k{k}'] = np.sin(2 * np.pi * k * df['calendar_hour'] / 24)
            self.registry.add_feature(f'fourier_daily_sin24_k{k}', 'fourier_daily', f'Daily sine harmonic {k}')
            
            # Daily cosine terms
            df[f'fourier_daily_cos24_k{k}'] = np.cos(2 * np.pi * k * df['calendar_hour'] / 24)
            self.registry.add_feature(f'fourier_daily_cos24_k{k}', 'fourier_daily', f'Daily cosine harmonic {k}')
        
        # Weekly Fourier features (P=168, K=1)
        weekly_k = getattr(config, 'fourier_weekly_k', 1)
        for k in range(1, weekly_k + 1):
            # Weekly sine terms (hour of week)
            hour_of_week = df['calendar_day_of_week'] * 24 + df['calendar_hour']
            df[f'fourier_weekly_sin168_k{k}'] = np.sin(2 * np.pi * k * hour_of_week / 168)
            self.registry.add_feature(f'fourier_weekly_sin168_k{k}', 'fourier_weekly', f'Weekly sine harmonic {k}')
            
            # Weekly cosine terms
            df[f'fourier_weekly_cos168_k{k}'] = np.cos(2 * np.pi * k * hour_of_week / 168)
            self.registry.add_feature(f'fourier_weekly_cos168_k{k}', 'fourier_weekly', f'Weekly cosine harmonic {k}')
        
        # Amplitude interaction: daily Fourier × is_peak
        for k in range(1, daily_k + 1):
            df[f'fourier_daily_x_peak_sin24_k{k}'] = df[f'fourier_daily_sin24_k{k}'] * df['calendar_is_peak']
            self.registry.add_feature(f'fourier_daily_x_peak_sin24_k{k}', 'fourier_daily_x_peak', f'Daily sine {k} × peak interaction')
            
            df[f'fourier_daily_x_peak_cos24_k{k}'] = df[f'fourier_daily_cos24_k{k}'] * df['calendar_is_peak']
            self.registry.add_feature(f'fourier_daily_x_peak_cos24_k{k}', 'fourier_daily_x_peak', f'Daily cosine {k} × peak interaction')
        
        return df
    
    def _add_demand_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add demand lag features."""
        df = df.copy()
        
        # Short lags
        short_lags = getattr(config, 'lags_demand_short', [1, 3, 6, 12])
        for lag in short_lags:
            df[f'demand_lag_short_{lag}h'] = df['demand_mw'].shift(lag)
            self.registry.add_feature(f'demand_lag_short_{lag}h', 'demand_lag_short', f'Demand lag {lag} hours')
        
        # Daily lags
        daily_lags = getattr(config, 'lags_demand_daily', [24, 48])
        for lag in daily_lags:
            df[f'demand_lag_daily_{lag}h'] = df['demand_mw'].shift(lag)
            self.registry.add_feature(f'demand_lag_daily_{lag}h', 'demand_lag_daily', f'Demand lag {lag} hours')
        
        # Rolling statistics
        df['demand_roll_24h_mean'] = df['demand_mw'].rolling(window=24, min_periods=1).mean()
        self.registry.add_feature('demand_roll_24h_mean', 'demand_roll_24h', '24-hour rolling mean of demand')
        
        df['demand_roll_24h_std'] = df['demand_mw'].rolling(window=24, min_periods=1).std()
        self.registry.add_feature('demand_roll_24h_std', 'demand_roll_24h', '24-hour rolling standard deviation of demand')
        
        return df
    
    def _add_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add weather features."""
        df = df.copy()
        
        # Current weather values
        df['weather_now_temp'] = df['temperature_celsius']
        self.registry.add_feature('weather_now_temp', 'weather_now', 'Current temperature (°C)')
        
        df['weather_now_humidity'] = df['humidity_percent']
        self.registry.add_feature('weather_now_humidity', 'weather_now', 'Current humidity (%)')
        
        df['weather_now_wind_speed'] = df['wind_speed_kmh']
        self.registry.add_feature('weather_now_wind_speed', 'weather_now', 'Current wind speed (km/h)')
        
        # Weather lags
        temp_lags = getattr(config, 'lags_temp', [3, 24])
        for lag in temp_lags:
            df[f'weather_lag_temp_{lag}h'] = df['temperature_celsius'].shift(lag)
            self.registry.add_feature(f'weather_lag_temp_{lag}h', 'weather_lag', f'Temperature lag {lag} hours')
        
        humidity_lags = getattr(config, 'lags_humidity', [3])
        for lag in humidity_lags:
            df[f'weather_lag_humidity_{lag}h'] = df['humidity_percent'].shift(lag)
            self.registry.add_feature(f'weather_lag_humidity_{lag}h', 'weather_lag', f'Humidity lag {lag} hours')
        
        wind_lags = getattr(config, 'lags_wind_speed', [20])
        for lag in wind_lags:
            df[f'weather_lag_wind_speed_{lag}h'] = df['wind_speed_kmh'].shift(lag)
            self.registry.add_feature(f'weather_lag_wind_speed_{lag}h', 'weather_lag', f'Wind speed lag {lag} hours')
        
        # Weather thresholds
        df['weather_thresholds_temp_above_30'] = np.maximum(0, df['temperature_celsius'] - 30)
        self.registry.add_feature('weather_thresholds_temp_above_30', 'weather_thresholds', 'Temperature above 30°C (max(0, temp-30))')
        
        return df
    
    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add interaction features."""
        df = df.copy()
        
        # Temperature × Humidity interaction
        df['interactions_temp_x_humidity'] = df['temperature_celsius'] * df['humidity_percent']
        self.registry.add_feature('interactions_temp_x_humidity', 'interactions', 'Temperature × Humidity interaction')
        
        return df
    
    def save_features(self, df: pd.DataFrame) -> str:
        """Save engineered features to parquet file."""
        output_path = self.data_out_dir / "features.parquet"
        df.to_parquet(output_path, index=False)
        return str(output_path)
    
    def save_registry(self):
        """Save feature registry to JSON and text files."""
        # Save as JSON
        json_path = self.reports_dir / "feature_registry.json"
        with open(json_path, 'w') as f:
            json.dump(self.registry.to_dict(), f, indent=2)
        
        # Save as human-readable text
        txt_path = self.reports_dir / "feature_registry.txt"
        with open(txt_path, 'w') as f:
            f.write("FEATURE REGISTRY\n")
            f.write("=" * 50 + "\n\n")
            
            for group, features in self.registry.get_features_by_group().items():
                f.write(f"GROUP: {group.upper()}\n")
                f.write("-" * 30 + "\n")
                for feature in features:
                    info = self.registry.get_feature_info(feature)
                    f.write(f"  {feature}: {info.get('description', 'No description')}\n")
                f.write(f"\nTotal features in {group}: {len(features)}\n\n")
            
            f.write("SUMMARY\n")
            f.write("-" * 30 + "\n")
            summary = self.registry.to_dict()['summary']
            f.write(f"Total features: {summary['total_features']}\n")
            f.write(f"Total groups: {summary['total_groups']}\n")
            for group, count in summary['features_per_group'].items():
                f.write(f"  {group}: {count} features\n")
    
    def print_summary(self, df: pd.DataFrame, output_path: str):
        """Print terminal summary of feature engineering."""
        print("\n" + "=" * 60)
        print("FEATURE ENGINEERING SUMMARY")
        print("=" * 60)
        
        print(f"Time range processed: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"Number of rows: {len(df):,}")
        print(f"Number of features: {len(df.columns) - 2}")  # Exclude timestamp and demand_mw
        
        print(f"\nFeature groups generated:")
        for group, features in self.registry.get_features_by_group().items():
            print(f"  {group}: {len(features)} features")
        
        print(f"\nSample features by group:")
        for group, features in self.registry.get_features_by_group().items():
            sample_features = features[:3]  # Show first 3 features per group
            print(f"  {group}: {', '.join(sample_features)}")
            if len(features) > 3:
                print(f"    ... and {len(features) - 3} more")
        
        print(f"\nSample data (first 5 rows):")
        # Show sample with grouped prefixes
        sample_cols = ['timestamp', 'demand_mw']
        for group in self.registry.get_features_by_group().keys():
            group_cols = [col for col in df.columns if col.startswith(group)]
            sample_cols.extend(group_cols[:2])  # Show first 2 features per group
        
        print(df[sample_cols].head().to_string())
        
        print(f"\nOutput saved to: {output_path}")
        print("=" * 60)


def main():
    """Main function to run feature engineering."""
    print("Starting Module 4 - Feature Engineering...")
    
    # Initialize feature engineer
    engineer = FeatureEngineer()
    
    try:
        # Engineer features
        df = engineer.engineer_features()
        
        # Save features
        output_path = engineer.save_features(df)
        
        # Save registry
        engineer.save_registry()
        
        # Print summary
        engineer.print_summary(df, output_path)
        
        print("Feature engineering completed successfully!")
        
    except Exception as e:
        print(f"Feature engineering failed: {e}")
        raise


if __name__ == "__main__":
    main()
