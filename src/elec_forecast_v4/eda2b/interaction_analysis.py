"""
Interaction Analysis Module

Analyzes interactions between weather variables and their combined effects on electricity demand:
- Temperature × Humidity interactions
- Extreme condition analysis
- Multi-variable interaction effects
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, List
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

from ..config import config


class InteractionAnalyzer:
    """Analyzes interactions between weather variables and demand."""
    
    def __init__(self):
        self.plots_dir = Path(config.reports_dir) / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform interaction analysis on the dataset.
        
        Args:
            df: DataFrame with demand, weather, and interaction features
        
        Returns:
            Dictionary with interaction analysis results
        """
        results = {}
        
        # 1. Temperature-Humidity interaction analysis
        results['temp_humidity_interaction'] = self._analyze_temp_humidity_interaction(df)
        
        # 2. Extreme conditions analysis
        results['extreme_conditions'] = self._analyze_extreme_conditions(df)
        
        # 3. Multi-variable interactions
        results['multi_variable_interactions'] = self._analyze_multi_variable_interactions(df)
        
        # 4. Create interaction plots
        results['plot_files'] = self._create_interaction_plots(df)
        
        return results
    
    def _analyze_temp_humidity_interaction(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze the interaction between temperature and humidity."""
        # Calculate interaction correlation
        interaction_corr, interaction_p = stats.pearsonr(df['demand_mw'], df['temp_humidity_interaction'])
        
        # Analyze different temperature-humidity combinations
        temp_quartiles = df['temperature_celsius'].quantile([0.25, 0.5, 0.75])
        humidity_quartiles = df['humidity_percent'].quantile([0.25, 0.5, 0.75])
        
        # Create temperature-humidity bins
        df_analysis = df.copy()
        
        # Create bins without labels first to get the actual number of bins
        temp_bins = [df_analysis['temperature_celsius'].min()] + list(temp_quartiles) + [df_analysis['temperature_celsius'].max()]
        humidity_bins = [df_analysis['humidity_percent'].min()] + list(humidity_quartiles) + [df_analysis['humidity_percent'].max()]
        
        # Remove duplicates and create appropriate labels
        temp_bins_unique = sorted(list(set(temp_bins)))
        humidity_bins_unique = sorted(list(set(humidity_bins)))
        
        temp_labels = [f'Bin_{i+1}' for i in range(len(temp_bins_unique) - 1)]
        humidity_labels = [f'Bin_{i+1}' for i in range(len(humidity_bins_unique) - 1)]
        
        df_analysis['temp_bin'] = pd.cut(df_analysis['temperature_celsius'], 
                                       bins=temp_bins_unique,
                                       labels=temp_labels)
        df_analysis['humidity_bin'] = pd.cut(df_analysis['humidity_percent'],
                                           bins=humidity_bins_unique,
                                           labels=humidity_labels)
        
        # Calculate mean demand for each combination
        interaction_effects = df_analysis.groupby(['temp_bin', 'humidity_bin'])['demand_mw'].mean().unstack()
        
        # Analyze extreme combinations
        high_temp_low_humidity = df[(df['temperature_celsius'] > temp_quartiles[0.75]) & 
                                   (df['humidity_percent'] < humidity_quartiles[0.25])]
        low_temp_high_humidity = df[(df['temperature_celsius'] < temp_quartiles[0.25]) & 
                                   (df['humidity_percent'] > humidity_quartiles[0.75])]
        
        return {
            'correlation': interaction_corr,
            'p_value': interaction_p,
            'interaction_effects': interaction_effects.to_dict(),
            'high_temp_low_humidity_count': len(high_temp_low_humidity),
            'high_temp_low_humidity_demand_mean': high_temp_low_humidity['demand_mw'].mean() if len(high_temp_low_humidity) > 0 else None,
            'low_temp_high_humidity_count': len(low_temp_high_humidity),
            'low_temp_high_humidity_demand_mean': low_temp_high_humidity['demand_mw'].mean() if len(low_temp_high_humidity) > 0 else None,
            'temp_quartiles': temp_quartiles.to_dict(),
            'humidity_quartiles': humidity_quartiles.to_dict()
        }
    
    def _analyze_extreme_conditions(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze demand patterns under extreme weather conditions."""
        # Define extreme conditions
        extreme_conditions = {
            'very_high_temp': df['temperature_celsius'] > df['temperature_celsius'].quantile(0.9),
            'very_low_temp': df['temperature_celsius'] < df['temperature_celsius'].quantile(0.1),
            'very_high_humidity': df['humidity_percent'] > df['humidity_percent'].quantile(0.9),
            'very_low_humidity': df['humidity_percent'] < df['humidity_percent'].quantile(0.1),
            'high_wind': df['wind_speed_kmh'] > df['wind_speed_kmh'].quantile(0.9),
            'precipitation': df['precipitation_mm'] > 0
        }
        
        extreme_analysis = {}
        for condition_name, condition_mask in extreme_conditions.items():
            extreme_data = df[condition_mask]
            normal_data = df[~condition_mask]
            
            if len(extreme_data) > 0 and len(normal_data) > 0:
                extreme_analysis[condition_name] = {
                    'count': len(extreme_data),
                    'demand_mean': extreme_data['demand_mw'].mean(),
                    'demand_std': extreme_data['demand_mw'].std(),
                    'normal_demand_mean': normal_data['demand_mw'].mean(),
                    'demand_difference': extreme_data['demand_mw'].mean() - normal_data['demand_mw'].mean(),
                    'demand_ratio': extreme_data['demand_mw'].mean() / normal_data['demand_mw'].mean()
                }
        
        # Analyze combined extreme conditions
        combined_extremes = {
            'hot_and_dry': (df['temperature_celsius'] > df['temperature_celsius'].quantile(0.8)) & 
                          (df['humidity_percent'] < df['humidity_percent'].quantile(0.2)),
            'cold_and_wet': (df['temperature_celsius'] < df['temperature_celsius'].quantile(0.2)) & 
                           (df['humidity_percent'] > df['humidity_percent'].quantile(0.8)),
            'hot_and_windy': (df['temperature_celsius'] > df['temperature_celsius'].quantile(0.8)) & 
                            (df['wind_speed_kmh'] > df['wind_speed_kmh'].quantile(0.8))
        }
        
        combined_analysis = {}
        for condition_name, condition_mask in combined_extremes.items():
            extreme_data = df[condition_mask]
            if len(extreme_data) > 0:
                combined_analysis[condition_name] = {
                    'count': len(extreme_data),
                    'demand_mean': extreme_data['demand_mw'].mean(),
                    'demand_std': extreme_data['demand_mw'].std()
                }
        
        return {
            'single_extremes': extreme_analysis,
            'combined_extremes': combined_analysis
        }
    
    def _analyze_multi_variable_interactions(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze interactions between multiple weather variables."""
        # Create polynomial features for interaction analysis
        weather_features = ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh']
        available_features = [f for f in weather_features if f in df.columns]
        
        if len(available_features) >= 2:
            X = df[available_features].fillna(df[available_features].mean())
            y = df['demand_mw']
            
            # Create polynomial features (degree 2 for interactions)
            poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
            X_poly = poly.fit_transform(X)
            
            # Fit linear model with interactions
            model = LinearRegression()
            model.fit(X_poly, y)
            
            # Get feature names for interactions
            feature_names = poly.get_feature_names_out(available_features)
            
            # Create interaction importance dictionary
            interaction_importance = {}
            for name, coef in zip(feature_names, model.coef_):
                if 'x' in name and name.count('x') > 1:  # Interaction terms
                    interaction_importance[name] = abs(coef)
            
            # Sort by importance
            interaction_importance = dict(sorted(interaction_importance.items(), 
                                               key=lambda x: x[1], reverse=True))
            
            return {
                'interaction_importance': interaction_importance,
                'model_r2': r2_score(y, model.predict(X_poly)),
                'top_interactions': list(interaction_importance.keys())[:5]
            }
        
        return {'interaction_importance': {}, 'model_r2': 0, 'top_interactions': []}
    
    def _create_interaction_plots(self, df: pd.DataFrame) -> List[str]:
        """Create interaction visualization plots."""
        plot_files = []
        
        # 1. Temperature-Humidity interaction heatmap
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Create temperature-humidity bins for heatmap
        temp_bins = pd.cut(df['temperature_celsius'], bins=10, labels=False)
        humidity_bins = pd.cut(df['humidity_percent'], bins=10, labels=False)
        
        # Create pivot table for heatmap
        df_plot = df.copy()
        df_plot['temp_bin'] = temp_bins
        df_plot['humidity_bin'] = humidity_bins
        
        heatmap_data = df_plot.groupby(['temp_bin', 'humidity_bin'])['demand_mw'].mean().unstack()
        
        # Plot heatmap
        sns.heatmap(heatmap_data, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[0, 0])
        axes[0, 0].set_title('Demand Heatmap: Temperature vs Humidity')
        axes[0, 0].set_xlabel('Humidity Bin')
        axes[0, 0].set_ylabel('Temperature Bin')
        
        # 2. 3D scatter plot (2D projection)
        scatter = axes[0, 1].scatter(df['temperature_celsius'], df['humidity_percent'], 
                                   c=df['demand_mw'], cmap='viridis', alpha=0.6, s=20)
        axes[0, 1].set_xlabel('Temperature (°C)')
        axes[0, 1].set_ylabel('Humidity (%)')
        axes[0, 1].set_title('Demand vs Temperature-Humidity (Color-coded)')
        plt.colorbar(scatter, ax=axes[0, 1], label='Demand (MW)')
        
        # 3. Interaction effect plot
        temp_range = np.linspace(df['temperature_celsius'].min(), df['temperature_celsius'].max(), 50)
        humidity_levels = [df['humidity_percent'].quantile(0.25), 
                          df['humidity_percent'].quantile(0.5), 
                          df['humidity_percent'].quantile(0.75)]
        
        for i, humidity in enumerate(humidity_levels):
            # Simple linear model with interaction
            X = df[['temperature_celsius', 'humidity_percent', 'temp_humidity_interaction']].fillna(0)
            y = df['demand_mw']
            
            model = LinearRegression()
            model.fit(X, y)
            
            # Predict for different temperature levels at fixed humidity
            X_pred = np.column_stack([temp_range, np.full_like(temp_range, humidity), 
                                    temp_range * humidity])
            y_pred = model.predict(X_pred)
            
            label = f'Humidity {humidity:.1f}%'
            axes[1, 0].plot(temp_range, y_pred, label=label, linewidth=2)
        
        axes[1, 0].set_xlabel('Temperature (°C)')
        axes[1, 0].set_ylabel('Predicted Demand (MW)')
        axes[1, 0].set_title('Temperature Effect at Different Humidity Levels')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Extreme conditions comparison
        extreme_conditions = {
            'Normal': ~((df['temperature_celsius'] > df['temperature_celsius'].quantile(0.9)) |
                       (df['temperature_celsius'] < df['temperature_celsius'].quantile(0.1)) |
                       (df['humidity_percent'] > df['humidity_percent'].quantile(0.9)) |
                       (df['humidity_percent'] < df['humidity_percent'].quantile(0.1))),
            'Extreme': ((df['temperature_celsius'] > df['temperature_celsius'].quantile(0.9)) |
                       (df['temperature_celsius'] < df['temperature_celsius'].quantile(0.1)) |
                       (df['humidity_percent'] > df['humidity_percent'].quantile(0.9)) |
                       (df['humidity_percent'] < df['humidity_percent'].quantile(0.1)))
        }
        
        demand_data = []
        labels = []
        for condition_name, condition_mask in extreme_conditions.items():
            if condition_mask.sum() > 0:
                demand_data.append(df[condition_mask]['demand_mw'].values)
                labels.append(f'{condition_name} (n={condition_mask.sum()})')
        
        if demand_data:
            axes[1, 1].boxplot(demand_data, labels=labels)
            axes[1, 1].set_ylabel('Demand (MW)')
            axes[1, 1].set_title('Demand Distribution: Normal vs Extreme Conditions')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_file = self.plots_dir / "eda2b_interaction_analysis.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        plot_files.append(str(plot_file))
        
        return plot_files
