"""
Conditional Analysis Module

Analyzes demand vs weather variables stratified by different conditions:
- Weekday vs Weekend
- Peak vs Off-peak hours
- Day vs Night
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, Tuple, List
from scipy import stats
from sklearn.linear_model import LinearRegression

from ..config import config


class ConditionalAnalyzer:
    """Analyzes conditional relationships between demand and weather variables."""
    
    def __init__(self):
        self.plots_dir = Path(config.reports_dir) / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform conditional analysis on the dataset.
        
        Args:
            df: DataFrame with demand, weather, and time-based features
        
        Returns:
            Dictionary with conditional analysis results
        """
        results = {}
        
        # 1. Weekday vs Weekend analysis
        results['weekday_weekend_differences'] = self._analyze_weekday_weekend(df)
        
        # 2. Peak vs Off-peak analysis
        results['peak_offpeak_differences'] = self._analyze_peak_offpeak(df)
        
        # 3. Day vs Night analysis
        results['day_night_differences'] = self._analyze_day_night(df)
        
        # 4. Create conditional plots
        results['plot_files'] = self._create_conditional_plots(df)
        
        return results
    
    def _analyze_weekday_weekend(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze differences between weekday and weekend patterns."""
        weekday_data = df[~df['is_weekend']]
        weekend_data = df[df['is_weekend']]
        
        # Calculate basic statistics
        weekday_demand_mean = weekday_data['demand_mw'].mean()
        weekend_demand_mean = weekend_data['demand_mw'].mean()
        demand_diff = weekday_demand_mean - weekend_demand_mean
        
        # Analyze temperature effects
        weekday_temp_corr, _ = stats.pearsonr(weekday_data['demand_mw'], weekday_data['temperature_celsius'])
        weekend_temp_corr, _ = stats.pearsonr(weekend_data['demand_mw'], weekend_data['temperature_celsius'])
        temp_effect_diff = weekday_temp_corr - weekend_temp_corr
        
        # Analyze humidity effects
        weekday_humidity_corr, _ = stats.pearsonr(weekday_data['demand_mw'], weekday_data['humidity_percent'])
        weekend_humidity_corr, _ = stats.pearsonr(weekend_data['demand_mw'], weekend_data['humidity_percent'])
        humidity_effect_diff = weekday_humidity_corr - weekend_humidity_corr
        
        return {
            'demand_diff': demand_diff,
            'weekday_demand_mean': weekday_demand_mean,
            'weekend_demand_mean': weekend_demand_mean,
            'temp_effect_diff': temp_effect_diff,
            'weekday_temp_corr': weekday_temp_corr,
            'weekend_temp_corr': weekend_temp_corr,
            'humidity_effect_diff': humidity_effect_diff,
            'weekday_humidity_corr': weekday_humidity_corr,
            'weekend_humidity_corr': weekend_humidity_corr,
            'weekday_count': len(weekday_data),
            'weekend_count': len(weekend_data)
        }
    
    def _analyze_peak_offpeak(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze differences between peak and off-peak hours."""
        peak_data = df[df['is_peak_hour']]
        offpeak_data = df[~df['is_peak_hour']]
        
        # Calculate basic statistics
        peak_demand_mean = peak_data['demand_mw'].mean()
        offpeak_demand_mean = offpeak_data['demand_mw'].mean()
        demand_diff = peak_demand_mean - offpeak_demand_mean
        
        # Analyze temperature effects
        peak_temp_corr, _ = stats.pearsonr(peak_data['demand_mw'], peak_data['temperature_celsius'])
        offpeak_temp_corr, _ = stats.pearsonr(offpeak_data['demand_mw'], offpeak_data['temperature_celsius'])
        temp_effect_diff = peak_temp_corr - offpeak_temp_corr
        
        # Analyze humidity effects
        peak_humidity_corr, _ = stats.pearsonr(peak_data['demand_mw'], peak_data['humidity_percent'])
        offpeak_humidity_corr, _ = stats.pearsonr(offpeak_data['demand_mw'], offpeak_data['humidity_percent'])
        humidity_effect_diff = peak_humidity_corr - offpeak_humidity_corr
        
        return {
            'demand_diff': demand_diff,
            'peak_demand_mean': peak_demand_mean,
            'offpeak_demand_mean': offpeak_demand_mean,
            'temp_effect_diff': temp_effect_diff,
            'peak_temp_corr': peak_temp_corr,
            'offpeak_temp_corr': offpeak_temp_corr,
            'humidity_effect_diff': humidity_effect_diff,
            'peak_humidity_corr': peak_humidity_corr,
            'offpeak_humidity_corr': offpeak_humidity_corr,
            'peak_count': len(peak_data),
            'offpeak_count': len(offpeak_data)
        }
    
    def _analyze_day_night(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze differences between day and night patterns."""
        night_data = df[df['is_night']]
        day_data = df[~df['is_night']]
        
        # Calculate basic statistics
        day_demand_mean = day_data['demand_mw'].mean()
        night_demand_mean = night_data['demand_mw'].mean()
        demand_diff = day_demand_mean - night_demand_mean
        
        # Analyze temperature effects
        day_temp_corr, _ = stats.pearsonr(day_data['demand_mw'], day_data['temperature_celsius'])
        night_temp_corr, _ = stats.pearsonr(night_data['demand_mw'], night_data['temperature_celsius'])
        temp_effect_diff = day_temp_corr - night_temp_corr
        
        # Analyze humidity effects
        day_humidity_corr, _ = stats.pearsonr(day_data['demand_mw'], day_data['humidity_percent'])
        night_humidity_corr, _ = stats.pearsonr(night_data['demand_mw'], night_data['humidity_percent'])
        humidity_effect_diff = day_humidity_corr - night_humidity_corr
        
        return {
            'demand_diff': demand_diff,
            'day_demand_mean': day_demand_mean,
            'night_demand_mean': night_demand_mean,
            'temp_effect_diff': temp_effect_diff,
            'day_temp_corr': day_temp_corr,
            'night_temp_corr': night_temp_corr,
            'humidity_effect_diff': humidity_effect_diff,
            'day_humidity_corr': day_humidity_corr,
            'night_humidity_corr': night_humidity_corr,
            'day_count': len(day_data),
            'night_count': len(night_data)
        }
    
    def _create_conditional_plots(self, df: pd.DataFrame) -> List[str]:
        """Create conditional joint plots."""
        plot_files = []
        
        # 1. Weekday vs Weekend plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Temperature vs Demand
        weekday_data = df[~df['is_weekend']]
        weekend_data = df[df['is_weekend']]
        
        axes[0, 0].scatter(weekday_data['temperature_celsius'], weekday_data['demand_mw'], 
                          alpha=0.6, s=20, label='Weekday', color='blue')
        axes[0, 0].scatter(weekend_data['temperature_celsius'], weekend_data['demand_mw'], 
                          alpha=0.6, s=20, label='Weekend', color='red')
        axes[0, 0].set_xlabel('Temperature (°C)')
        axes[0, 0].set_ylabel('Demand (MW)')
        axes[0, 0].set_title('Demand vs Temperature: Weekday vs Weekend')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Humidity vs Demand
        axes[0, 1].scatter(weekday_data['humidity_percent'], weekday_data['demand_mw'], 
                          alpha=0.6, s=20, label='Weekday', color='blue')
        axes[0, 1].scatter(weekend_data['humidity_percent'], weekend_data['demand_mw'], 
                          alpha=0.6, s=20, label='Weekend', color='red')
        axes[0, 1].set_xlabel('Humidity (%)')
        axes[0, 1].set_ylabel('Demand (MW)')
        axes[0, 1].set_title('Demand vs Humidity: Weekday vs Weekend')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Peak vs Off-peak plots
        peak_data = df[df['is_peak_hour']]
        offpeak_data = df[~df['is_peak_hour']]
        
        axes[1, 0].scatter(peak_data['temperature_celsius'], peak_data['demand_mw'], 
                          alpha=0.6, s=20, label='Peak Hours', color='orange')
        axes[1, 0].scatter(offpeak_data['temperature_celsius'], offpeak_data['demand_mw'], 
                          alpha=0.6, s=20, label='Off-peak Hours', color='green')
        axes[1, 0].set_xlabel('Temperature (°C)')
        axes[1, 0].set_ylabel('Demand (MW)')
        axes[1, 0].set_title('Demand vs Temperature: Peak vs Off-peak')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Day vs Night plots
        day_data = df[~df['is_night']]
        night_data = df[df['is_night']]
        
        axes[1, 1].scatter(day_data['temperature_celsius'], day_data['demand_mw'], 
                          alpha=0.6, s=20, label='Day', color='yellow')
        axes[1, 1].scatter(night_data['temperature_celsius'], night_data['demand_mw'], 
                          alpha=0.6, s=20, label='Night', color='purple')
        axes[1, 1].set_xlabel('Temperature (°C)')
        axes[1, 1].set_ylabel('Demand (MW)')
        axes[1, 1].set_title('Demand vs Temperature: Day vs Night')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_file = self.plots_dir / "eda2b_conditional_plots.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        plot_files.append(str(plot_file))
        
        # 2. Conditional correlation heatmap
        self._create_conditional_correlation_heatmap(df)
        plot_files.append(str(self.plots_dir / "eda2b_conditional_correlations.png"))
        
        return plot_files
    
    def _create_conditional_correlation_heatmap(self, df: pd.DataFrame) -> None:
        """Create correlation heatmap for different conditions."""
        # Create correlation matrices for different conditions
        conditions = {
            'Weekday': ~df['is_weekend'],
            'Weekend': df['is_weekend'],
            'Peak Hours': df['is_peak_hour'],
            'Off-peak Hours': ~df['is_peak_hour'],
            'Day': ~df['is_night'],
            'Night': df['is_night']
        }
        
        # Calculate correlations for each condition
        correlation_data = {}
        for condition_name, condition_mask in conditions.items():
            subset = df[condition_mask]
            if len(subset) > 10:  # Only if we have enough data
                numeric_cols = ['demand_mw', 'temperature_celsius', 'humidity_percent', 
                               'wind_speed_kmh', 'precipitation_mm']
                available_cols = [col for col in numeric_cols if col in subset.columns]
                if len(available_cols) >= 2:
                    corr_matrix = subset[available_cols].corr()
                    correlation_data[condition_name] = corr_matrix
        
        # Create subplot grid
        n_conditions = len(correlation_data)
        n_cols = 3
        n_rows = (n_conditions + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6 * n_rows))
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for i, (condition_name, corr_matrix) in enumerate(correlation_data.items()):
            if i < len(axes):
                sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                           square=True, linewidths=0.5, fmt='.2f', ax=axes[i])
                axes[i].set_title(f'Correlation Matrix: {condition_name}')
        
        # Hide empty subplots
        for i in range(len(correlation_data), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plot_file = self.plots_dir / "eda2b_conditional_correlations.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
