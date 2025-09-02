"""
Advanced Seasonality Analysis Module

Performs advanced seasonality analysis including:
- Joint seasonality decomposition of demand and weather
- Comparison of seasonal patterns
- Multi-period seasonality analysis
- Seasonal correlation analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, List
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf
from sklearn.decomposition import PCA

from ..config import config


class AdvancedSeasonalityAnalyzer:
    """Analyzes advanced seasonality patterns in the time series data."""
    
    def __init__(self):
        self.plots_dir = Path(config.reports_dir) / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform advanced seasonality analysis on the dataset.
        
        Args:
            df: DataFrame with demand and weather data
        
        Returns:
            Dictionary with advanced seasonality analysis results
        """
        results = {}
        
        # 1. Joint seasonality decomposition
        results['joint_decomposition'] = self._analyze_joint_decomposition(df)
        
        # 2. Multi-period seasonality
        results['multi_period_seasonality'] = self._analyze_multi_period_seasonality(df)
        
        # 3. Seasonal correlation analysis
        results['seasonal_correlations'] = self._analyze_seasonal_correlations(df)
        
        # 4. Seasonal pattern comparison
        results['seasonal_patterns'] = self._analyze_seasonal_patterns(df)
        
        # 5. Create advanced seasonality plots
        results['plot_files'] = self._create_advanced_seasonality_plots(df)
        
        return results
    
    def _analyze_joint_decomposition(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Perform joint seasonality decomposition of demand and weather variables."""
        # Set timestamp as index for decomposition
        df_indexed = df.set_index('timestamp')
        
        decomposition_results = {}
        
        # Variables to decompose
        variables = ['demand_mw', 'temperature_celsius', 'humidity_percent']
        available_variables = [var for var in variables if var in df_indexed.columns]
        
        for var in available_variables:
            try:
                # Perform seasonal decomposition
                decomposition = seasonal_decompose(df_indexed[var], period=24, extrapolate_trend='freq')
                
                decomposition_results[var] = {
                    'trend': decomposition.trend,
                    'seasonal': decomposition.seasonal,
                    'residual': decomposition.resid,
                    'observed': decomposition.observed
                }
            except Exception as e:
                decomposition_results[var] = {'error': str(e)}
        
        # Calculate seasonal correlations between variables
        seasonal_correlations = {}
        if 'demand_mw' in decomposition_results and 'temperature_celsius' in decomposition_results:
            try:
                demand_seasonal = decomposition_results['demand_mw']['seasonal']
                temp_seasonal = decomposition_results['temperature_celsius']['seasonal']
                
                # Remove NaN values
                mask = ~(np.isnan(demand_seasonal) | np.isnan(temp_seasonal))
                if mask.sum() > 0:
                    corr, p_value = stats.pearsonr(demand_seasonal[mask], temp_seasonal[mask])
                    seasonal_correlations['demand_temp'] = {'correlation': corr, 'p_value': p_value}
            except:
                pass
        
        if 'demand_mw' in decomposition_results and 'humidity_percent' in decomposition_results:
            try:
                demand_seasonal = decomposition_results['demand_mw']['seasonal']
                humidity_seasonal = decomposition_results['humidity_percent']['seasonal']
                
                mask = ~(np.isnan(demand_seasonal) | np.isnan(humidity_seasonal))
                if mask.sum() > 0:
                    corr, p_value = stats.pearsonr(demand_seasonal[mask], humidity_seasonal[mask])
                    seasonal_correlations['demand_humidity'] = {'correlation': corr, 'p_value': p_value}
            except:
                pass
        
        return {
            'decompositions': decomposition_results,
            'seasonal_correlations': seasonal_correlations
        }
    
    def _analyze_multi_period_seasonality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze seasonality at multiple periods (hourly, daily, weekly)."""
        df_analysis = df.copy()
        df_analysis['hour'] = df_analysis['timestamp'].dt.hour
        df_analysis['day_of_week'] = df_analysis['timestamp'].dt.dayofweek
        df_analysis['day_of_month'] = df_analysis['timestamp'].dt.day
        
        multi_period_results = {}
        
        # Hourly patterns
        hourly_patterns = {}
        for col in ['demand_mw', 'temperature_celsius', 'humidity_percent']:
            if col in df_analysis.columns:
                hourly_avg = df_analysis.groupby('hour')[col].agg(['mean', 'std']).to_dict()
                hourly_patterns[col] = hourly_avg
        
        multi_period_results['hourly'] = hourly_patterns
        
        # Daily patterns (day of week)
        daily_patterns = {}
        for col in ['demand_mw', 'temperature_celsius', 'humidity_percent']:
            if col in df_analysis.columns:
                daily_avg = df_analysis.groupby('day_of_week')[col].agg(['mean', 'std']).to_dict()
                daily_patterns[col] = daily_avg
        
        multi_period_results['daily'] = daily_patterns
        
        # Day of month patterns
        dom_patterns = {}
        for col in ['demand_mw', 'temperature_celsius', 'humidity_percent']:
            if col in df_analysis.columns:
                dom_avg = df_analysis.groupby('day_of_month')[col].agg(['mean', 'std']).to_dict()
                dom_patterns[col] = dom_avg
        
        multi_period_results['day_of_month'] = dom_patterns
        
        return multi_period_results
    
    def _analyze_seasonal_correlations(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze correlations between variables at different seasonal periods."""
        df_analysis = df.copy()
        df_analysis['hour'] = df_analysis['timestamp'].dt.hour
        df_analysis['day_of_week'] = df_analysis['timestamp'].dt.dayofweek
        
        seasonal_correlations = {}
        
        # Hourly correlations
        hourly_correlations = {}
        for hour in range(24):
            hour_data = df_analysis[df_analysis['hour'] == hour]
            if len(hour_data) > 10:
                correlations = {}
                for col in ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh']:
                    if col in hour_data.columns:
                        corr, p_value = stats.pearsonr(hour_data['demand_mw'], hour_data[col])
                        correlations[col] = {'correlation': corr, 'p_value': p_value}
                hourly_correlations[f'hour_{hour}'] = correlations
        
        seasonal_correlations['hourly'] = hourly_correlations
        
        # Daily correlations
        daily_correlations = {}
        for day in range(7):
            day_data = df_analysis[df_analysis['day_of_week'] == day]
            if len(day_data) > 10:
                correlations = {}
                for col in ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh']:
                    if col in day_data.columns:
                        corr, p_value = stats.pearsonr(day_data['demand_mw'], day_data[col])
                        correlations[col] = {'correlation': corr, 'p_value': p_value}
                daily_correlations[f'day_{day}'] = correlations
        
        seasonal_correlations['daily'] = daily_correlations
        
        return seasonal_correlations
    
    def _analyze_seasonal_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze and compare seasonal patterns between variables."""
        df_analysis = df.copy()
        df_analysis['hour'] = df_analysis['timestamp'].dt.hour
        df_analysis['day_of_week'] = df_analysis['timestamp'].dt.dayofweek
        
        pattern_analysis = {}
        
        # Analyze peak hours for different variables
        peak_analysis = {}
        for col in ['demand_mw', 'temperature_celsius', 'humidity_percent']:
            if col in df_analysis.columns:
                hourly_avg = df_analysis.groupby('hour')[col].mean()
                peak_hour = hourly_avg.idxmax()
                trough_hour = hourly_avg.idxmin()
                peak_value = hourly_avg.max()
                trough_value = hourly_avg.min()
                
                peak_analysis[col] = {
                    'peak_hour': int(peak_hour),
                    'trough_hour': int(trough_hour),
                    'peak_value': float(peak_value),
                    'trough_value': float(trough_value),
                    'amplitude': float(peak_value - trough_value)
                }
        
        pattern_analysis['peak_analysis'] = peak_analysis
        
        # Analyze phase differences
        if 'demand_mw' in peak_analysis and 'temperature_celsius' in peak_analysis:
            demand_peak = peak_analysis['demand_mw']['peak_hour']
            temp_peak = peak_analysis['temperature_celsius']['peak_hour']
            phase_diff = abs(demand_peak - temp_peak)
            
            pattern_analysis['phase_differences'] = {
                'demand_temp_phase_diff': phase_diff,
                'demand_peak_hour': demand_peak,
                'temp_peak_hour': temp_peak
            }
        
        # Analyze seasonal strength
        seasonal_strength = {}
        for col in ['demand_mw', 'temperature_celsius', 'humidity_percent']:
            if col in df_analysis.columns:
                hourly_avg = df_analysis.groupby('hour')[col].mean()
                overall_mean = hourly_avg.mean()
                seasonal_variance = hourly_avg.var()
                total_variance = df_analysis[col].var()
                
                if total_variance > 0:
                    strength = seasonal_variance / total_variance
                else:
                    strength = 0
                
                seasonal_strength[col] = {
                    'seasonal_strength': float(strength),
                    'overall_mean': float(overall_mean),
                    'seasonal_variance': float(seasonal_variance),
                    'total_variance': float(total_variance)
                }
        
        pattern_analysis['seasonal_strength'] = seasonal_strength
        
        return pattern_analysis
    
    def _create_advanced_seasonality_plots(self, df: pd.DataFrame) -> List[str]:
        """Create advanced seasonality analysis plots."""
        plot_files = []
        
        # 1. Joint decomposition plots
        df_indexed = df.set_index('timestamp')
        
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        
        variables = ['demand_mw', 'temperature_celsius', 'humidity_percent']
        available_variables = [var for var in variables if var in df_indexed.columns]
        
        for i, var in enumerate(available_variables):
            try:
                decomposition = seasonal_decompose(df_indexed[var], period=24, extrapolate_trend='freq')
                
                # Observed
                axes[i, 0].plot(decomposition.observed.index, decomposition.observed.values, alpha=0.7)
                axes[i, 0].set_title(f'{var} - Observed')
                axes[i, 0].grid(True, alpha=0.3)
                
                # Trend
                axes[i, 1].plot(decomposition.trend.index, decomposition.trend.values, color='red', alpha=0.7)
                axes[i, 1].set_title(f'{var} - Trend')
                axes[i, 1].grid(True, alpha=0.3)
                
                # Seasonal
                axes[i, 2].plot(decomposition.seasonal.index, decomposition.seasonal.values, color='green', alpha=0.7)
                axes[i, 2].set_title(f'{var} - Seasonal')
                axes[i, 2].grid(True, alpha=0.3)
                
            except Exception as e:
                axes[i, 0].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', transform=axes[i, 0].transAxes)
                axes[i, 1].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', transform=axes[i, 1].transAxes)
                axes[i, 2].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', transform=axes[i, 2].transAxes)
        
        plt.tight_layout()
        plot_file = self.plots_dir / "eda2b_joint_decomposition.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        plot_files.append(str(plot_file))
        
        # 2. Multi-period seasonality comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        df_analysis = df.copy()
        df_analysis['hour'] = df_analysis['timestamp'].dt.hour
        df_analysis['day_of_week'] = df_analysis['timestamp'].dt.dayofweek
        
        # Hourly patterns comparison
        if 'demand_mw' in df_analysis.columns and 'temperature_celsius' in df_analysis.columns:
            hourly_demand = df_analysis.groupby('hour')['demand_mw'].mean()
            hourly_temp = df_analysis.groupby('hour')['temperature_celsius'].mean()
            
            ax1 = axes[0, 0]
            ax2 = ax1.twinx()
            
            line1 = ax1.plot(hourly_demand.index, hourly_demand.values, 'b-', label='Demand', linewidth=2)
            line2 = ax2.plot(hourly_temp.index, hourly_temp.values, 'r-', label='Temperature', linewidth=2)
            
            ax1.set_xlabel('Hour of Day')
            ax1.set_ylabel('Demand (MW)', color='b')
            ax2.set_ylabel('Temperature (°C)', color='r')
            ax1.set_title('Hourly Patterns: Demand vs Temperature')
            ax1.grid(True, alpha=0.3)
            
            # Combine legends
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax1.legend(lines, labels, loc='upper left')
        
        # Daily patterns comparison
        if 'demand_mw' in df_analysis.columns and 'temperature_celsius' in df_analysis.columns:
            daily_demand = df_analysis.groupby('day_of_week')['demand_mw'].mean()
            daily_temp = df_analysis.groupby('day_of_week')['temperature_celsius'].mean()
            
            ax1 = axes[0, 1]
            ax2 = ax1.twinx()
            
            line1 = ax1.plot(daily_demand.index, daily_demand.values, 'b-', label='Demand', linewidth=2)
            line2 = ax2.plot(daily_temp.index, daily_temp.values, 'r-', label='Temperature', linewidth=2)
            
            ax1.set_xlabel('Day of Week')
            ax1.set_ylabel('Demand (MW)', color='b')
            ax2.set_ylabel('Temperature (°C)', color='r')
            ax1.set_title('Daily Patterns: Demand vs Temperature')
            ax1.set_xticks(range(7))
            ax1.set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
            ax1.grid(True, alpha=0.3)
            
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax1.legend(lines, labels, loc='upper left')
        
        # Seasonal correlation heatmap
        if 'demand_mw' in df_analysis.columns:
            # Calculate hourly correlations
            hourly_correlations = []
            for hour in range(24):
                hour_data = df_analysis[df_analysis['hour'] == hour]
                if len(hour_data) > 5:
                    corr_temp = hour_data['demand_mw'].corr(hour_data['temperature_celsius']) if 'temperature_celsius' in hour_data.columns else 0
                    corr_humidity = hour_data['demand_mw'].corr(hour_data['humidity_percent']) if 'humidity_percent' in hour_data.columns else 0
                    hourly_correlations.append([corr_temp, corr_humidity])
                else:
                    hourly_correlations.append([0, 0])
            
            if hourly_correlations:
                corr_matrix = np.array(hourly_correlations)
                sns.heatmap(corr_matrix.T, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                           xticklabels=range(24), yticklabels=['Temperature', 'Humidity'], ax=axes[1, 0])
                axes[1, 0].set_title('Hourly Correlations with Demand')
                axes[1, 0].set_xlabel('Hour of Day')
        
        # Seasonal strength comparison
        if 'demand_mw' in df_analysis.columns:
            variables = ['demand_mw', 'temperature_celsius', 'humidity_percent']
            available_vars = [var for var in variables if var in df_analysis.columns]
            
            seasonal_strengths = []
            var_names = []
            
            for var in available_vars:
                hourly_avg = df_analysis.groupby('hour')[var].mean()
                overall_mean = hourly_avg.mean()
                seasonal_variance = hourly_avg.var()
                total_variance = df_analysis[var].var()
                
                if total_variance > 0:
                    strength = seasonal_variance / total_variance
                else:
                    strength = 0
                
                seasonal_strengths.append(strength)
                var_names.append(var)
            
            if seasonal_strengths:
                axes[1, 1].bar(var_names, seasonal_strengths, alpha=0.7)
                axes[1, 1].set_ylabel('Seasonal Strength')
                axes[1, 1].set_title('Seasonal Strength Comparison')
                axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_file = self.plots_dir / "eda2b_advanced_seasonality.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        plot_files.append(str(plot_file))
        
        return plot_files
