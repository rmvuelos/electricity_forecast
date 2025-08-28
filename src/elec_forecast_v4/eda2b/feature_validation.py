"""
Feature Validation Module

Recalculates feature importance including:
- Interaction features
- Lagged features
- Enhanced feature engineering
- Permutation importance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, List
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

from ..config import config


class FeatureValidator:
    """Validates and enhances feature importance analysis."""
    
    def __init__(self):
        self.plots_dir = Path(config.reports_dir) / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform enhanced feature validation analysis.
        
        Args:
            df: DataFrame with demand, weather, and engineered features
        
        Returns:
            Dictionary with feature validation results
        """
        results = {}
        
        # 1. Enhanced feature importance with interactions
        results['enhanced_importance'] = self._analyze_enhanced_importance(df)
        
        # 2. Lagged feature importance
        results['lagged_importance'] = self._analyze_lagged_importance(df)
        
        # 3. Permutation importance analysis
        results['permutation_importance'] = self._analyze_permutation_importance(df)
        
        # 4. Feature stability analysis
        results['feature_stability'] = self._analyze_feature_stability(df)
        
        # 5. Create feature validation plots
        results['plot_files'] = self._create_feature_validation_plots(df)
        
        return results
    
    def _analyze_enhanced_importance(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze feature importance including interaction features."""
        # Prepare enhanced feature set
        enhanced_features = []
        
        # Basic weather features
        weather_features = ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh', 
                          'precipitation_mm', 'wind_direction_degrees']
        available_weather = [f for f in weather_features if f in df.columns]
        enhanced_features.extend(available_weather)
        
        # Time-based features
        time_features = ['hour', 'day_of_week', 'is_weekend', 'is_peak_hour', 'is_night']
        available_time = [f for f in time_features if f in df.columns]
        enhanced_features.extend(available_time)
        
        # Interaction features
        interaction_features = ['temp_humidity_interaction', 'temp_squared']
        available_interactions = [f for f in interaction_features if f in df.columns]
        enhanced_features.extend(available_interactions)
        
        # Create additional interaction features
        if 'temperature_celsius' in df.columns and 'wind_speed_kmh' in df.columns:
            df['temp_wind_interaction'] = df['temperature_celsius'] * df['wind_speed_kmh']
            enhanced_features.append('temp_wind_interaction')
        
        if 'humidity_percent' in df.columns and 'wind_speed_kmh' in df.columns:
            df['humidity_wind_interaction'] = df['humidity_percent'] * df['wind_speed_kmh']
            enhanced_features.append('humidity_wind_interaction')
        
        # Prepare data
        X = df[enhanced_features].fillna(0)
        y = df['demand_mw']
        
        # Calculate mutual information
        mi_scores = mutual_info_regression(X, y, random_state=42)
        
        # Create feature importance dictionary
        feature_importance = {}
        for feature, score in zip(enhanced_features, mi_scores):
            feature_importance[feature] = score
        
        # Sort by importance
        feature_importance = dict(sorted(feature_importance.items(), 
                                       key=lambda x: x[1], reverse=True))
        
        # Compare with baseline (basic weather features only)
        baseline_features = [f for f in available_weather if f in X.columns]
        if baseline_features:
            X_baseline = X[baseline_features]
            mi_baseline = mutual_info_regression(X_baseline, y, random_state=42)
            baseline_importance = dict(zip(baseline_features, mi_baseline))
            baseline_importance = dict(sorted(baseline_importance.items(), 
                                            key=lambda x: x[1], reverse=True))
            
            # Calculate improvement
            top_baseline = list(baseline_importance.keys())[0] if baseline_importance else None
            top_enhanced = list(feature_importance.keys())[0] if feature_importance else None
            
            if top_baseline and top_enhanced:
                baseline_score = baseline_importance[top_baseline]
                enhanced_score = feature_importance[top_enhanced]
                improvement = (enhanced_score - baseline_score) / baseline_score if baseline_score > 0 else 0
            else:
                improvement = 0
        else:
            baseline_importance = {}
            improvement = 0
            top_enhanced = list(feature_importance.keys())[0] if feature_importance else None
        
        return {
            'enhanced_importance': feature_importance,
            'baseline_importance': baseline_importance,
            'top_feature': top_enhanced,
            'improvement': improvement,
            'feature_count': len(enhanced_features)
        }
    
    def _analyze_lagged_importance(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze importance of lagged features."""
        # Create lagged features
        lagged_features = []
        max_lag = min(24, len(df) // 4)  # Up to 24 hours or 1/4 of data
        
        # Lagged demand features
        for lag in [1, 2, 3, 6, 12, 24]:
            if lag < len(df):
                df[f'demand_lag_{lag}h'] = df['demand_mw'].shift(lag)
                lagged_features.append(f'demand_lag_{lag}h')
        
        # Lagged weather features
        weather_cols = ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh']
        available_weather = [col for col in weather_cols if col in df.columns]
        
        for col in available_weather:
            for lag in [1, 2, 3, 6, 12]:
                if lag < len(df):
                    df[f'{col}_lag_{lag}h'] = df[col].shift(lag)
                    lagged_features.append(f'{col}_lag_{lag}h')
        
        # Prepare data
        X = df[lagged_features].fillna(0)
        y = df['demand_mw']
        
        if len(X) > 0 and X.shape[1] > 0:
            # Calculate mutual information
            mi_scores = mutual_info_regression(X, y, random_state=42)
            
            # Create feature importance dictionary
            lagged_importance = {}
            for feature, score in zip(lagged_features, mi_scores):
                lagged_importance[feature] = score
            
            # Sort by importance
            lagged_importance = dict(sorted(lagged_importance.items(), 
                                          key=lambda x: x[1], reverse=True))
            
            # Find optimal lags
            optimal_lags = {}
            for col in available_weather:
                col_lags = {k: v for k, v in lagged_importance.items() if k.startswith(f'{col}_lag_')}
                if col_lags:
                    optimal_lag = max(col_lags.items(), key=lambda x: x[1])
                    optimal_lags[col] = optimal_lag[0]
        else:
            lagged_importance = {}
            optimal_lags = {}
        
        return {
            'lagged_importance': lagged_importance,
            'optimal_lags': optimal_lags,
            'lagged_feature_count': len(lagged_features)
        }
    
    def _analyze_permutation_importance(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze permutation importance using Random Forest."""
        # Prepare comprehensive feature set
        all_features = []
        
        # Basic features
        basic_features = ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh', 
                         'precipitation_mm', 'wind_direction_degrees', 'hour', 'day_of_week']
        available_basic = [f for f in basic_features if f in df.columns]
        all_features.extend(available_basic)
        
        # Interaction features
        interaction_features = ['temp_humidity_interaction', 'temp_squared']
        available_interactions = [f for f in interaction_features if f in df.columns]
        all_features.extend(available_interactions)
        
        # Lagged features (simplified set)
        lagged_features = []
        for lag in [1, 6, 12]:
            if lag < len(df):
                df[f'demand_lag_{lag}h'] = df['demand_mw'].shift(lag)
                lagged_features.append(f'demand_lag_{lag}h')
        
        all_features.extend(lagged_features)
        
        # Prepare data
        X = df[all_features].fillna(0)
        y = df['demand_mw']
        
        if len(X) > 0 and X.shape[1] > 0:
            # Train Random Forest
            rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X, y)
            
            # Calculate permutation importance
            perm_importance = permutation_importance(rf, X, y, n_repeats=10, random_state=42)
            
            # Create importance dictionary
            importance_dict = {}
            for feature, importance in zip(all_features, perm_importance.importances_mean):
                importance_dict[feature] = importance
            
            # Sort by importance
            importance_dict = dict(sorted(importance_dict.items(), 
                                        key=lambda x: x[1], reverse=True))
            
            # Cross-validation score
            cv_scores = cross_val_score(rf, X, y, cv=5, scoring='r2')
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
        else:
            importance_dict = {}
            cv_mean = 0
            cv_std = 0
        
        return {
            'permutation_importance': importance_dict,
            'cv_score_mean': cv_mean,
            'cv_score_std': cv_std,
            'feature_count': len(all_features)
        }
    
    def _analyze_feature_stability(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze feature importance stability across different time periods."""
        # Split data into time periods
        df_sorted = df.sort_values('timestamp')
        n_periods = 3
        period_length = len(df_sorted) // n_periods
        
        stability_results = {}
        
        for i in range(n_periods):
            start_idx = i * period_length
            end_idx = (i + 1) * period_length if i < n_periods - 1 else len(df_sorted)
            
            period_data = df_sorted.iloc[start_idx:end_idx]
            
            # Basic features for stability analysis
            features = ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh']
            available_features = [f for f in features if f in period_data.columns]
            
            if len(available_features) > 0 and len(period_data) > 10:
                X = period_data[available_features].fillna(0)
                y = period_data['demand_mw']
                
                # Calculate mutual information
                mi_scores = mutual_info_regression(X, y, random_state=42)
                
                period_importance = {}
                for feature, score in zip(available_features, mi_scores):
                    period_importance[feature] = score
                
                stability_results[f'period_{i+1}'] = period_importance
        
        # Calculate stability metrics
        if len(stability_results) > 1:
            # Get all features across periods
            all_features = set()
            for period_data in stability_results.values():
                all_features.update(period_data.keys())
            
            stability_metrics = {}
            for feature in all_features:
                scores = []
                for period_data in stability_results.values():
                    if feature in period_data:
                        scores.append(period_data[feature])
                
                if len(scores) > 1:
                    stability_metrics[feature] = {
                        'mean_score': np.mean(scores),
                        'std_score': np.std(scores),
                        'cv_score': np.std(scores) / np.mean(scores) if np.mean(scores) > 0 else 0
                    }
        else:
            stability_metrics = {}
        
        return {
            'period_importance': stability_results,
            'stability_metrics': stability_metrics
        }
    
    def _create_feature_validation_plots(self, df: pd.DataFrame) -> List[str]:
        """Create feature validation plots."""
        plot_files = []
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Enhanced feature importance
        enhanced_features = []
        weather_features = ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh', 
                          'precipitation_mm', 'wind_direction_degrees']
        available_weather = [f for f in weather_features if f in df.columns]
        enhanced_features.extend(available_weather)
        
        time_features = ['hour', 'day_of_week', 'is_weekend', 'is_peak_hour', 'is_night']
        available_time = [f for f in time_features if f in df.columns]
        enhanced_features.extend(available_time)
        
        interaction_features = ['temp_humidity_interaction', 'temp_squared']
        available_interactions = [f for f in interaction_features if f in df.columns]
        enhanced_features.extend(available_interactions)
        
        if 'temperature_celsius' in df.columns and 'wind_speed_kmh' in df.columns:
            df['temp_wind_interaction'] = df['temperature_celsius'] * df['wind_speed_kmh']
            enhanced_features.append('temp_wind_interaction')
        
        if 'humidity_percent' in df.columns and 'wind_speed_kmh' in df.columns:
            df['humidity_wind_interaction'] = df['humidity_percent'] * df['wind_speed_kmh']
            enhanced_features.append('humidity_wind_interaction')
        
        X = df[enhanced_features].fillna(0)
        y = df['demand_mw']
        
        if len(X) > 0 and X.shape[1] > 0:
            mi_scores = mutual_info_regression(X, y, random_state=42)
            feature_importance = dict(zip(enhanced_features, mi_scores))
            feature_importance = dict(sorted(feature_importance.items(), 
                                           key=lambda x: x[1], reverse=True))
            
            # Plot top features
            top_features = list(feature_importance.keys())[:10]
            top_scores = [feature_importance[f] for f in top_features]
            
            axes[0, 0].barh(range(len(top_features)), top_scores, alpha=0.7)
            axes[0, 0].set_yticks(range(len(top_features)))
            axes[0, 0].set_yticklabels(top_features)
            axes[0, 0].set_xlabel('Mutual Information Score')
            axes[0, 0].set_title('Enhanced Feature Importance (Top 10)')
            axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Lagged feature importance
        lagged_features = []
        for lag in [1, 2, 3, 6, 12, 24]:
            if lag < len(df):
                df[f'demand_lag_{lag}h'] = df['demand_mw'].shift(lag)
                lagged_features.append(f'demand_lag_{lag}h')
        
        for col in ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh']:
            if col in df.columns:
                for lag in [1, 2, 3, 6, 12]:
                    if lag < len(df):
                        df[f'{col}_lag_{lag}h'] = df[col].shift(lag)
                        lagged_features.append(f'{col}_lag_{lag}h')
        
        X_lagged = df[lagged_features].fillna(0)
        y_lagged = df['demand_mw']
        
        if len(X_lagged) > 0 and X_lagged.shape[1] > 0:
            mi_lagged = mutual_info_regression(X_lagged, y_lagged, random_state=42)
            lagged_importance = dict(zip(lagged_features, mi_lagged))
            lagged_importance = dict(sorted(lagged_importance.items(), 
                                          key=lambda x: x[1], reverse=True))
            
            # Plot top lagged features
            top_lagged = list(lagged_importance.keys())[:10]
            top_lagged_scores = [lagged_importance[f] for f in top_lagged]
            
            axes[0, 1].barh(range(len(top_lagged)), top_lagged_scores, alpha=0.7, color='orange')
            axes[0, 1].set_yticks(range(len(top_lagged)))
            axes[0, 1].set_yticklabels(top_lagged)
            axes[0, 1].set_xlabel('Mutual Information Score')
            axes[0, 1].set_title('Lagged Feature Importance (Top 10)')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Permutation importance
        all_features = []
        basic_features = ['temperature_celsius', 'humidity_percent', 'wind_speed_kmh', 
                         'precipitation_mm', 'wind_direction_degrees', 'hour', 'day_of_week']
        available_basic = [f for f in basic_features if f in df.columns]
        all_features.extend(available_basic)
        
        interaction_features = ['temp_humidity_interaction', 'temp_squared']
        available_interactions = [f for f in interaction_features if f in df.columns]
        all_features.extend(available_interactions)
        
        for lag in [1, 6, 12]:
            if lag < len(df):
                df[f'demand_lag_{lag}h'] = df['demand_mw'].shift(lag)
                all_features.append(f'demand_lag_{lag}h')
        
        X_perm = df[all_features].fillna(0)
        y_perm = df['demand_mw']
        
        if len(X_perm) > 0 and X_perm.shape[1] > 0:
            rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X_perm, y_perm)
            
            perm_importance = permutation_importance(rf, X_perm, y_perm, n_repeats=10, random_state=42)
            
            importance_dict = dict(zip(all_features, perm_importance.importances_mean))
            importance_dict = dict(sorted(importance_dict.items(), 
                                        key=lambda x: x[1], reverse=True))
            
            # Plot top permutation features
            top_perm = list(importance_dict.keys())[:10]
            top_perm_scores = [importance_dict[f] for f in top_perm]
            
            axes[1, 0].barh(range(len(top_perm)), top_perm_scores, alpha=0.7, color='green')
            axes[1, 0].set_yticks(range(len(top_perm)))
            axes[1, 0].set_yticklabels(top_perm)
            axes[1, 0].set_xlabel('Permutation Importance')
            axes[1, 0].set_title('Permutation Importance (Top 10)')
            axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Feature comparison
        if 'feature_importance' in locals() and 'lagged_importance' in locals() and 'importance_dict' in locals():
            # Compare top features across methods
            methods = {
                'Enhanced': feature_importance,
                'Lagged': lagged_importance,
                'Permutation': importance_dict
            }
            
            # Get common features
            common_features = set()
            for method_data in methods.values():
                common_features.update(list(method_data.keys())[:5])
            
            if common_features:
                comparison_data = []
                feature_names = []
                
                for feature in list(common_features)[:5]:
                    feature_names.append(feature)
                    scores = []
                    for method_name, method_data in methods.items():
                        score = method_data.get(feature, 0)
                        scores.append(score)
                    comparison_data.append(scores)
                
                if comparison_data:
                    comparison_data = np.array(comparison_data)
                    x = np.arange(len(feature_names))
                    width = 0.25
                    
                    for i, method_name in enumerate(methods.keys()):
                        axes[1, 1].bar(x + i * width, comparison_data[:, i], width, 
                                      label=method_name, alpha=0.7)
                    
                    axes[1, 1].set_xlabel('Features')
                    axes[1, 1].set_ylabel('Importance Score')
                    axes[1, 1].set_title('Feature Importance Comparison')
                    axes[1, 1].set_xticks(x + width)
                    axes[1, 1].set_xticklabels(feature_names, rotation=45)
                    axes[1, 1].legend()
                    axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_file = self.plots_dir / "eda2b_feature_validation.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        plot_files.append(str(plot_file))
        
        return plot_files
