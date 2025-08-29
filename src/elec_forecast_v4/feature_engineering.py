"""
Feature Engineering Module - Global Direct Model (Issue-Time Lags)

Creates a unified feature set for 72-hour hourly forecasts using issue-time lags.
All features are computed at forecast issue time (t0) and include:
- Issue-time demand lags (y[t0-1], y[t0-2], etc.)
- Calendar features for target time (t0+h)
- Weather features for target time (t0+h)
- Horizon feature (integer hours ahead)
- No target-time lags or future-dependent features
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta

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


class GlobalDirectFeatureEngineer:
    """Engineers features for electricity demand forecasting using issue-time lags."""
    
    def __init__(self):
        self.registry = FeatureRegistry()
        self.data_in_dir = Path(config.data_dir)
        self.data_out_dir = Path(config.data_dir).parent / "processed"
        self.reports_dir = Path(config.reports_dir)
        
        # Create output directories
        self.data_out_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        # Define issue-time lags (relative to t0)
        self.issue_time_lags = [1, 2, 3, 6, 12, 24, 48, 168]  # hours
        
        # Define horizons for training
        self.horizons = list(range(1, 73))  # 1-72 hours ahead
    
    def create_features_unified(self, 
                               demand_df: pd.DataFrame, 
                               weather_df: pd.DataFrame,
                               issue_times: Optional[pd.Series] = None,
                               horizons: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Unified feature creation for both training and forecasting.
        
        Args:
            demand_df: Demand data with timestamp and demand_mw columns
            weather_df: Weather data with timestamp and weather columns
            issue_times: Series of issue times (t0). If None, uses all demand timestamps
            horizons: List of horizons to create features for. If None, uses self.horizons
            
        Returns:
            DataFrame with features for each (issue_time, horizon) combination
        """
        # Merge data
        df = pd.merge(demand_df, weather_df, on='timestamp', how='inner')
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Set default issue times if not provided
        if issue_times is None:
            issue_times = df['timestamp']
        
        # Set default horizons if not provided
        if horizons is None:
            horizons = self.horizons
        
        # Create features for each (issue_time, horizon) combination
        feature_rows = []
        
        for issue_time in issue_times:
            for horizon in horizons:
                # Target time = issue_time + horizon
                target_time = issue_time + timedelta(hours=horizon)
                
                # Create features for this combination
                features = self._create_single_feature_row(df, issue_time, target_time, horizon)
                feature_rows.append(features)
        
        # Combine all feature rows
        result_df = pd.DataFrame(feature_rows)
        
        # Add target variable for training (actual demand at target time)
        result_df['target_demand_mw'] = result_df.apply(
            lambda row: self._get_demand_at_time(df, row['target_timestamp']), axis=1
        )
        
        return result_df
    
    def create_features_unified_vectorized(self, 
                                         demand_df: pd.DataFrame, 
                                         weather_df: pd.DataFrame,
                                         issue_times: Optional[pd.Series] = None,
                                         horizons: Optional[List[int]] = None) -> pd.DataFrame:
        """
        ULTRA-FAST vectorized feature creation - avoids nested loops entirely.
        
        This is the fastest approach for large datasets.
        """
        # Merge data
        df = pd.merge(demand_df, weather_df, on='timestamp', how='inner')
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Set defaults
        if issue_times is None:
            issue_times = df['timestamp']
        if horizons is None:
            horizons = self.horizons
        
        # Create index for fast lookups
        df_indexed = df.set_index('timestamp')
        
        # Create all combinations using pandas operations
        combinations = []
        for issue_time in issue_times:
            for horizon in horizons:
                combinations.append({
                    'issue_timestamp': issue_time,
                    'horizon': horizon,
                    'target_timestamp': issue_time + timedelta(hours=horizon)
                })
        
        # Create DataFrame with all combinations
        result_df = pd.DataFrame(combinations)
        
        # Vectorized feature creation
        result_df = self._add_features_vectorized(result_df, df_indexed)
        
        return result_df
    
    def _add_features_vectorized(self, result_df: pd.DataFrame, df_indexed: pd.DataFrame) -> pd.DataFrame:
        """Add all features using vectorized operations."""
        
        # Issue-time demand lags (vectorized)
        for lag in self.issue_time_lags:
            lag_times = result_df['issue_timestamp'] - timedelta(hours=lag)
            result_df[f'demand_lag_{lag}h'] = self._get_values_vectorized(df_indexed['demand_mw'], lag_times)
        
        # Calendar features for target time (vectorized)
        target_times = pd.to_datetime(result_df['target_timestamp'])
        result_df['day_of_week'] = target_times.dt.dayofweek
        result_df['is_weekend'] = result_df['day_of_week'].isin([5, 6]).astype(int)
        result_df['hour'] = target_times.dt.hour
        result_df['is_peak'] = result_df['hour'].between(8, 20).astype(int)
        result_df['month'] = target_times.dt.month
        result_df['day'] = target_times.dt.day
        
        # Weather features for target time (vectorized)
        result_df['temperature_celsius'] = self._get_values_vectorized(df_indexed['temperature_celsius'], target_times)
        result_df['humidity_percent'] = self._get_values_vectorized(df_indexed['humidity_percent'], target_times)
        result_df['wind_speed_kmh'] = self._get_values_vectorized(df_indexed['wind_speed_kmh'], target_times)
        result_df['wind_direction_degrees'] = self._get_values_vectorized(df_indexed.get('wind_direction_degrees', 0), target_times)
        result_df['precipitation_mm'] = self._get_values_vectorized(df_indexed.get('precipitation_mm', 0), target_times)
        
        # Weather thresholds
        result_df['temp_above_30'] = np.maximum(0, result_df['temperature_celsius'] - 30)
        
        # Fourier features (vectorized)
        hour = result_df['hour']
        day_of_week = result_df['day_of_week']
        hour_of_week = day_of_week * 24 + hour
        
        # Daily Fourier features
        for k in range(1, 4):
            result_df[f'fourier_daily_sin24_k{k}'] = np.sin(2 * np.pi * k * hour / 24)
            result_df[f'fourier_daily_cos24_k{k}'] = np.cos(2 * np.pi * k * hour / 24)
        
        # Weekly Fourier features
        result_df['fourier_weekly_sin168_k1'] = np.sin(2 * np.pi * 1 * hour_of_week / 168)
        result_df['fourier_weekly_cos168_k1'] = np.cos(2 * np.pi * 1 * hour_of_week / 168)
        
        # Interaction features (vectorized)
        result_df['temp_x_humidity'] = result_df['temperature_celsius'] * result_df['humidity_percent']
        
        # Fourier × Peak interactions
        is_peak = result_df['is_peak']
        for k in range(1, 4):
            result_df[f'fourier_daily_x_peak_sin24_k{k}'] = result_df[f'fourier_daily_sin24_k{k}'] * is_peak
            result_df[f'fourier_daily_x_peak_cos24_k{k}'] = result_df[f'fourier_daily_cos24_k{k}'] * is_peak
        
        # Target variable
        result_df['target_demand_mw'] = self._get_values_vectorized(df_indexed['demand_mw'], target_times)
        
        return result_df
    
    def _get_values_vectorized(self, series: pd.Series, timestamps: pd.Series) -> pd.Series:
        """Get values for multiple timestamps using vectorized operations."""
        # Convert to numpy arrays for easier handling
        series_values = series.values
        series_index = series.index.values
        timestamps_values = timestamps.values
        
        # Initialize result array
        result = np.full(len(timestamps_values), np.nan)
        
        # For each timestamp, find the closest match
        for i, target_time in enumerate(timestamps_values):
            # Find exact match first
            exact_match = np.where(series_index == target_time)[0]
            if len(exact_match) > 0:
                result[i] = series_values[exact_match[0]]
            else:
                # Find closest match
                time_diff = np.abs(series_index - target_time)
                closest_idx = np.argmin(time_diff)
                result[i] = series_values[closest_idx]
        
        return pd.Series(result, index=timestamps.index)
    
    def _create_single_feature_row(self, 
                                  df: pd.DataFrame, 
                                  issue_time: pd.Timestamp, 
                                  target_time: pd.Timestamp, 
                                  horizon: int) -> Dict[str, Any]:
        """Create features for a single (issue_time, horizon) combination."""
        features = {
            'issue_timestamp': issue_time,
            'target_timestamp': target_time,
            'horizon': horizon
        }
        
        # Issue-time demand lags (relative to t0)
        for lag in self.issue_time_lags:
            lag_time = issue_time - timedelta(hours=lag)
            lag_demand = self._get_demand_at_time(df, lag_time)
            features[f'demand_lag_{lag}h'] = lag_demand
        
        # Calendar features for target time (t0+h)
        features.update(self._get_calendar_features(target_time))
        
        # Weather features for target time (t0+h)
        features.update(self._get_weather_features(df, target_time))
        
        # Fourier features for target time
        features.update(self._get_fourier_features(target_time))
        
        # Interaction features
        features.update(self._get_interaction_features(features))
        
        return features
    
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
    
    def _get_weather_features(self, df: pd.DataFrame, target_time: pd.Timestamp) -> Dict[str, float]:
        """Get weather features for target time."""
        # Try exact match first
        exact_match = df[df['timestamp'] == target_time]
        if len(exact_match) > 0:
            row = exact_match.iloc[0]
        else:
            # Find closest timestamp
            time_diff = abs(df['timestamp'] - target_time)
            closest_idx = time_diff.idxmin()
            row = df.loc[closest_idx]
        
        weather_features = {
            'temperature_celsius': row['temperature_celsius'],
            'humidity_percent': row['humidity_percent'],
            'wind_speed_kmh': row['wind_speed_kmh'],
            'wind_direction_degrees': row.get('wind_direction_degrees', 0),
            'precipitation_mm': row.get('precipitation_mm', 0)
        }
        
        # Weather thresholds
        weather_features['temp_above_30'] = max(0, row['temperature_celsius'] - 30)
        
        return weather_features
    
    def _get_calendar_features(self, target_time: pd.Timestamp) -> Dict[str, Any]:
        """Get calendar features for target time."""
        features = {
            'day_of_week': target_time.dayofweek,  # 0=Monday, 6=Sunday
            'is_weekend': int(target_time.dayofweek in [5, 6]),
            'hour': target_time.hour,
            'is_peak': int(8 <= target_time.hour <= 20),
            'month': target_time.month,
            'day': target_time.day
        }
        
        return features
    
    def _get_fourier_features(self, target_time: pd.Timestamp) -> Dict[str, float]:
        """Get Fourier features for target time."""
        hour = target_time.hour
        day_of_week = target_time.dayofweek
        hour_of_week = day_of_week * 24 + hour
        
        features = {}
        
        # Daily Fourier features (P=24, K=3)
        for k in range(1, 4):
            features[f'fourier_daily_sin24_k{k}'] = np.sin(2 * np.pi * k * hour / 24)
            features[f'fourier_daily_cos24_k{k}'] = np.cos(2 * np.pi * k * hour / 24)
        
        # Weekly Fourier features (P=168, K=1)
        features['fourier_weekly_sin168_k1'] = np.sin(2 * np.pi * 1 * hour_of_week / 168)
        features['fourier_weekly_cos168_k1'] = np.cos(2 * np.pi * 1 * hour_of_week / 168)
        
        return features
    
    def _get_interaction_features(self, features: Dict[str, Any]) -> Dict[str, float]:
        """Get interaction features."""
        interactions = {}
        
        # Temperature × Humidity
        interactions['temp_x_humidity'] = features['temperature_celsius'] * features['humidity_percent']
        
        # Fourier × Peak interactions
        is_peak = features['is_peak']
        for k in range(1, 4):
            interactions[f'fourier_daily_x_peak_sin24_k{k}'] = features[f'fourier_daily_sin24_k{k}'] * is_peak
            interactions[f'fourier_daily_x_peak_cos24_k{k}'] = features[f'fourier_daily_cos24_k{k}'] * is_peak
        
        return interactions
    
    def engineer_features(self) -> pd.DataFrame:
        """
        Main method to engineer features for training - USING FAST VECTORIZED APPROACH.
        
        Returns:
            DataFrame with all engineered features for training
        """
        # Load raw data
        demand_df, weather_df = self._load_and_merge_data()
        
        # Create features for training using the FAST vectorized approach
        print("Using ULTRA-FAST vectorized feature engineering...")
        df = self.create_features_unified_vectorized(demand_df, weather_df)
        
        # Register features
        self._register_features(df)
        
        return df
    
    def _load_and_merge_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load and merge REE and weather data."""
        # Load REE data
        ree_path = self.data_in_dir / "ree.parquet"
        weather_path = self.data_in_dir / "weather.parquet"
        
        if not ree_path.exists():
            raise FileNotFoundError(f"REE data not found at {ree_path}")
        if not weather_path.exists():
            raise FileNotFoundError(f"Weather data not found at {weather_path}")
        
        demand_df = pd.read_parquet(ree_path)
        weather_df = pd.read_parquet(weather_path)
        
        # Ensure timestamps are datetime
        demand_df['timestamp'] = pd.to_datetime(demand_df['timestamp'])
        weather_df['timestamp'] = pd.to_datetime(weather_df['timestamp'])
        
        return demand_df, weather_df
    
    def _register_features(self, df: pd.DataFrame):
        """Register all features in the registry."""
        # Issue-time lags
        for lag in self.issue_time_lags:
            self.registry.add_feature(
                f'demand_lag_{lag}h', 
                'issue_time_lags', 
                f'Demand lag {lag} hours from issue time'
            )
        
        # Calendar features
        calendar_features = ['day_of_week', 'is_weekend', 'hour', 'is_peak', 'month', 'day']
        for feature in calendar_features:
            self.registry.add_feature(feature, 'calendar', f'Calendar feature: {feature}')
        
        # Weather features
        weather_features = ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh', 
                          'wind_direction_degrees', 'precipitation_mm', 'temp_above_30']
        for feature in weather_features:
            self.registry.add_feature(feature, 'weather', f'Weather feature: {feature}')
        
        # Fourier features
        fourier_features = [col for col in df.columns if col.startswith('fourier_')]
        for feature in fourier_features:
            group = 'fourier_daily' if 'daily' in feature else 'fourier_weekly'
            self.registry.add_feature(feature, group, f'Fourier feature: {feature}')
        
        # Interaction features
        interaction_features = [col for col in df.columns if col.startswith(('temp_x_', 'fourier_daily_x_peak_'))]
        for feature in interaction_features:
            self.registry.add_feature(feature, 'interactions', f'Interaction feature: {feature}')
        
        # Horizon feature
        self.registry.add_feature('horizon', 'horizon', 'Forecast horizon (hours ahead)')
    
    def save_features(self, df: pd.DataFrame) -> str:
        """Save engineered features to parquet file."""
        output_path = self.data_out_dir / "features_global_direct.parquet"
        df.to_parquet(output_path, index=False)
        return str(output_path)
    
    def save_registry(self):
        """Save feature registry to JSON and text files."""
        # Save as JSON
        json_path = self.reports_dir / "feature_registry_global_direct.json"
        with open(json_path, 'w') as f:
            json.dump(self.registry.to_dict(), f, indent=2)
        
        # Save as human-readable text
        txt_path = self.reports_dir / "feature_registry_global_direct.txt"
        with open(txt_path, 'w') as f:
            f.write("GLOBAL DIRECT FEATURE REGISTRY\n")
            f.write("=" * 50 + "\n\n")
            f.write("Model Type: Global Direct (Issue-Time Lags)\n")
            f.write(f"Issue-Time Lags: {self.issue_time_lags}\n")
            f.write(f"Horizons: {self.horizons}\n\n")
            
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
        print("GLOBAL DIRECT FEATURE ENGINEERING SUMMARY")
        print("=" * 60)
        
        print(f"Model Type: Global Direct (Issue-Time Lags)")
        print(f"Issue-Time Lags: {self.issue_time_lags}")
        print(f"Horizons: {self.horizons}")
        print(f"Time range: {df['issue_timestamp'].min()} to {df['issue_timestamp'].max()}")
        print(f"Number of samples: {len(df):,}")
        print(f"Number of features: {len(df.columns) - 4}")  # Exclude timestamps, horizon, target
        
        print(f"\nFeature groups generated:")
        for group, features in self.registry.get_features_by_group().items():
            print(f"  {group}: {len(features)} features")
        
        print(f"\nSample features by group:")
        for group, features in self.registry.get_features_by_group().items():
            sample_features = features[:3]  # Show first 3 features per group
            print(f"  {group}: {', '.join(sample_features)}")
            if len(features) > 3:
                print(f"    ... and {len(features) - 3} more")
        
        print(f"\nOutput saved to: {output_path}")
        print("=" * 60)


def main():
    """Main function to run feature engineering."""
    print("Starting Module 4 - Global Direct Feature Engineering...")
    
    # Initialize feature engineer
    engineer = GlobalDirectFeatureEngineer()
    
    try:
        # Engineer features
        df = engineer.engineer_features()
        print("Features engineered successfully!")
        
        # Save features
        output_path = engineer.save_features(df)
        print(f"Features saved to: {output_path}")
        
        # Save registry
        engineer.save_registry()
        print("Feature registry saved successfully!")

        # Print summary
        engineer.print_summary(df, output_path)
        
        print("Global Direct Feature Engineering completed successfully!")
        
    except Exception as e:
        print(f"Feature engineering failed: {e}")
        raise


if __name__ == "__main__":
    main()
