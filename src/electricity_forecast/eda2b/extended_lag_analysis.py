"""
Extended Lag Analysis Module

Analyzes lag effects beyond the standard 6-hour window:
- Extended demand auto-correlation (12-48h)
- Extended weather cross-correlations
- Delayed effects of heat waves and weather changes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, List
from scipy import stats
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.seasonal import seasonal_decompose

from ..config import config


class ExtendedLagAnalyzer:
    """Analyzes extended lag effects in the time series data."""
    
    def __init__(self):
        self.plots_dir = Path(config.reports_dir) / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform extended lag analysis on the dataset.
        
        Args:
            df: DataFrame with demand and weather data
        
        Returns:
            Dictionary with extended lag analysis results
        """
        results = {}
        
        # 1. Extended demand auto-correlation
        results['extended_demand_autocorr'] = self._analyze_extended_demand_autocorr(df)
        
        # 2. Extended weather cross-correlations
        results['extended_weather_crosscorr'] = self._analyze_extended_weather_crosscorr(df)
        
        # 3. Heat wave and weather event analysis
        results['weather_events'] = self._analyze_weather_events(df)
        
        # 4. Multi-day lag patterns
        results['multi_day_patterns'] = self._analyze_multi_day_patterns(df)
        
        # 5. Create extended lag plots
        results['plot_files'] = self._create_extended_lag_plots(df)
        
        return results
    
    def _analyze_extended_demand_autocorr(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze demand auto-correlation for extended lags (up to 48h)."""
        # Calculate auto-correlation for extended lags
        max_lag = min(48, len(df) // 4)  # Up to 48 hours or 1/4 of data length
        demand_autocorr = acf(df['demand_mw'].dropna(), nlags=max_lag)
        
        # Find significant lags (above 95% confidence interval)
        confidence_interval = 1.96 / np.sqrt(len(df['demand_mw'].dropna()))
        significant_lags = np.where(np.abs(demand_autocorr) > confidence_interval)[0]
        
        # Analyze daily patterns (24h, 48h)
        daily_lags = [24, 48]
        daily_autocorr = {}
        for lag in daily_lags:
            if lag < len(demand_autocorr):
                daily_autocorr[f'{lag}h'] = demand_autocorr[lag]
        
        # Find optimal lag for forecasting
        optimal_lag = significant_lags[np.argmax(np.abs(demand_autocorr[significant_lags]))] if len(significant_lags) > 0 else 1
        
        return {
            'autocorr_values': demand_autocorr.tolist(),
            'significant_lags': significant_lags.tolist(),
            'confidence_interval': confidence_interval,
            'daily_autocorr': daily_autocorr,
            'optimal_lag': int(optimal_lag),
            'max_lag': max_lag
        }
    
    def _analyze_extended_weather_crosscorr(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze cross-correlations between weather variables and demand for extended lags."""
        weather_cols = ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh']
        available_weather = [col for col in weather_cols if col in df.columns]
        
        max_lag = min(48, len(df) // 4)
        cross_correlations = {}
        optimal_lags = {}
        
        for col in available_weather:
            cross_corr = []
            for lag in range(max_lag + 1):
                if lag == 0:
                    corr = df['demand_mw'].corr(df[col])
                else:
                    corr = df['demand_mw'].corr(df[col].shift(lag))
                cross_corr.append(corr)
            
            cross_correlations[col] = cross_corr
            
            # Find optimal lag (maximum absolute correlation)
            optimal_lag = np.argmax(np.abs(cross_corr))
            optimal_lags[col] = int(optimal_lag)
        
        return {
            'cross_correlations': cross_correlations,
            'optimal_lags': optimal_lags,
            'max_lag': max_lag
        }
    
    def _analyze_weather_events(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze delayed effects of weather events and heat waves."""
        # Define weather events
        weather_events = {
            'heat_wave': df['temperature_celsius'] > df['temperature_celsius'].quantile(0.9),
            'cold_spell': df['temperature_celsius'] < df['temperature_celsius'].quantile(0.1),
            'high_humidity': df['humidity_percent'] > df['humidity_percent'].quantile(0.9),
            'low_humidity': df['humidity_percent'] < df['humidity_percent'].quantile(0.1),
            'windy_conditions': df['wind_speed_kmh'] > df['wind_speed_kmh'].quantile(0.9)
        }
        
        event_analysis = {}
        
        for event_name, event_mask in weather_events.items():
            event_indices = np.where(event_mask)[0]
            
            if len(event_indices) > 0:
                # Analyze demand patterns before, during, and after events
                event_effects = []
                
                for idx in event_indices:
                    # Check if we have enough data around the event
                    if idx >= 24 and idx + 24 < len(df):
                        # 24h before, during, and 24h after
                        before_demand = df.iloc[idx-24:idx]['demand_mw'].mean()
                        during_demand = df.iloc[idx]['demand_mw']
                        after_demand = df.iloc[idx+1:idx+25]['demand_mw'].mean()
                        
                        event_effects.append({
                            'before': before_demand,
                            'during': during_demand,
                            'after': after_demand,
                            'change_during': during_demand - before_demand,
                            'change_after': after_demand - during_demand
                        })
                
                if event_effects:
                    event_analysis[event_name] = {
                        'count': len(event_indices),
                        'avg_demand_before': np.mean([e['before'] for e in event_effects]),
                        'avg_demand_during': np.mean([e['during'] for e in event_effects]),
                        'avg_demand_after': np.mean([e['after'] for e in event_effects]),
                        'avg_change_during': np.mean([e['change_during'] for e in event_effects]),
                        'avg_change_after': np.mean([e['change_after'] for e in event_effects])
                    }
        
        return event_analysis
    
    def _analyze_multi_day_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze multi-day patterns and weekly cycles."""
        # Add day of week information
        df_analysis = df.copy()
        df_analysis['day_of_week'] = df_analysis['timestamp'].dt.dayofweek
        
        # Analyze weekly patterns
        weekly_patterns = {}
        for col in ['demand_mw', 'temperature_celsius', 'humidity_percent']:
            if col in df_analysis.columns:
                weekly_avg = df_analysis.groupby('day_of_week')[col].mean()
                weekly_patterns[col] = weekly_avg.to_dict()
        
        # Analyze day-to-day demand changes
        df_analysis['demand_change'] = df_analysis['demand_mw'].diff(24)  # 24h difference
        df_analysis['temp_change'] = df_analysis['temperature_celsius'].diff(24)
        
        # Correlation between weather changes and demand changes
        weather_demand_corr = {}
        for col in ['temp_change', 'humidity_percent']:
            if col in df_analysis.columns:
                # Create a temporary dataframe with both columns and drop NaN from both
                temp_df = df_analysis[['demand_change', col]].dropna()
                if len(temp_df) > 1:  # Need at least 2 points for correlation
                    corr, p_value = stats.pearsonr(temp_df['demand_change'], temp_df[col])
                    weather_demand_corr[col] = {'correlation': corr, 'p_value': p_value}
                else:
                    weather_demand_corr[col] = {'correlation': None, 'p_value': None}
        
        return {
            'weekly_patterns': weekly_patterns,
            'weather_demand_corr': weather_demand_corr,
            'avg_daily_demand_change': df_analysis['demand_change'].mean(),
            'avg_daily_temp_change': df_analysis['temp_change'].mean()
        }
    
    def _create_extended_lag_plots(self, df: pd.DataFrame) -> List[str]:
        """Create extended lag analysis plots."""
        plot_files = []
        
        # 1. Extended demand auto-correlation
        max_lag = min(48, len(df) // 4)
        demand_autocorr = acf(df['demand_mw'].dropna(), nlags=max_lag)
        confidence_interval = 1.96 / np.sqrt(len(df['demand_mw'].dropna()))
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Demand auto-correlation
        lags = range(len(demand_autocorr))
        axes[0, 0].plot(lags, demand_autocorr, marker='o', markersize=3, alpha=0.7)
        axes[0, 0].axhline(y=confidence_interval, color='red', linestyle='--', alpha=0.7, label='95% CI')
        axes[0, 0].axhline(y=-confidence_interval, color='red', linestyle='--', alpha=0.7)
        axes[0, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[0, 0].set_xlabel('Lag (hours)')
        axes[0, 0].set_ylabel('Auto-correlation')
        axes[0, 0].set_title('Extended Demand Auto-correlation')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Highlight daily lags
        daily_lags = [24, 48]
        for lag in daily_lags:
            if lag < len(demand_autocorr):
                axes[0, 0].axvline(x=lag, color='green', linestyle=':', alpha=0.7)
                axes[0, 0].text(lag, demand_autocorr[lag], f'{lag}h', 
                               ha='center', va='bottom', fontsize=8)
        
        # 2. Extended weather cross-correlations
        weather_cols = ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh']
        available_weather = [col for col in weather_cols if col in df.columns]
        
        for col in available_weather:
            cross_corr = []
            for lag in range(max_lag + 1):
                if lag == 0:
                    corr = df['demand_mw'].corr(df[col])
                else:
                    corr = df['demand_mw'].corr(df[col].shift(lag))
                cross_corr.append(corr)
            
            axes[0, 1].plot(range(len(cross_corr)), cross_corr, marker='o', 
                           markersize=3, alpha=0.7, label=col)
        
        axes[0, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[0, 1].set_xlabel('Lag (hours)')
        axes[0, 1].set_ylabel('Cross-correlation with Demand')
        axes[0, 1].set_title('Extended Weather Cross-correlations')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Weekly patterns
        df_analysis = df.copy()
        df_analysis['day_of_week'] = df_analysis['timestamp'].dt.dayofweek
        
        weekly_demand = df_analysis.groupby('day_of_week')['demand_mw'].mean()
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        
        axes[1, 0].bar(range(len(weekly_demand)), weekly_demand.values, alpha=0.7)
        axes[1, 0].set_xlabel('Day of Week')
        axes[1, 0].set_ylabel('Average Demand (MW)')
        axes[1, 0].set_title('Weekly Demand Pattern')
        axes[1, 0].set_xticks(range(len(day_names)))
        axes[1, 0].set_xticklabels(day_names)
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Day-to-day changes
        df_analysis['demand_change'] = df_analysis['demand_mw'].diff(24)
        df_analysis['temp_change'] = df_analysis['temperature_celsius'].diff(24)
        
        axes[1, 1].scatter(df_analysis['temp_change'].dropna(), 
                          df_analysis['demand_change'].dropna(), alpha=0.6, s=20)
        axes[1, 1].set_xlabel('24h Temperature Change (°C)')
        axes[1, 1].set_ylabel('24h Demand Change (MW)')
        axes[1, 1].set_title('Demand vs Temperature Changes')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add trend line
        temp_change = df_analysis['temp_change'].dropna()
        demand_change = df_analysis['demand_change'].dropna()
        if len(temp_change) > 0 and len(demand_change) > 0:
            z = np.polyfit(temp_change, demand_change, 1)
            p = np.poly1d(z)
            axes[1, 1].plot(temp_change, p(temp_change), "r--", alpha=0.8)
        
        plt.tight_layout()
        plot_file = self.plots_dir / "eda2b_extended_lag_analysis.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        plot_files.append(str(plot_file))
        
        return plot_files
