"""
Non-linear Analysis Module

Tests for non-linear relationships between weather variables and demand:
- U-shaped effects
- Threshold effects
- Piecewise relationships
- Polynomial fits
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, List, Tuple
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import cross_val_score

from ..config import config


class NonlinearAnalyzer:
    """Analyzes non-linear relationships between weather variables and demand."""
    
    def __init__(self):
        self.plots_dir = Path(config.reports_dir) / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform non-linear analysis on the dataset.
        
        Args:
            df: DataFrame with demand and weather data
        
        Returns:
            Dictionary with non-linear analysis results
        """
        results = {}
        
        # 1. Temperature non-linear analysis
        results['temperature_curves'] = self._analyze_temperature_nonlinear(df)
        
        # 2. Humidity non-linear analysis
        results['humidity_curves'] = self._analyze_humidity_nonlinear(df)
        
        # 3. Threshold analysis
        results['threshold_effects'] = self._analyze_threshold_effects(df)
        
        # 4. Piecewise regression analysis
        results['piecewise_analysis'] = self._analyze_piecewise_relationships(df)
        
        # 5. Create non-linear plots
        results['plot_files'] = self._create_nonlinear_plots(df)
        
        return results
    
    def _analyze_temperature_nonlinear(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze non-linear relationships between temperature and demand."""
        X = df['temperature_celsius'].values.reshape(-1, 1)
        y = df['demand_mw'].values
        
        # Remove NaN values
        mask = ~(np.isnan(X.flatten()) | np.isnan(y))
        X_clean = X[mask]
        y_clean = y[mask]
        
        if len(X_clean) < 10:
            return {'best_fit': 'insufficient_data', 'r2_score': 0}
        
        # Test different polynomial degrees
        polynomial_results = {}
        for degree in [1, 2, 3, 4]:
            try:
                poly = PolynomialFeatures(degree=degree, include_bias=False)
                X_poly = poly.fit_transform(X_clean)
                
                model = LinearRegression()
                model.fit(X_poly, y_clean)
                y_pred = model.predict(X_poly)
                
                r2 = r2_score(y_clean, y_pred)
                mse = mean_squared_error(y_clean, y_pred)
                
                # Cross-validation score
                cv_scores = cross_val_score(model, X_poly, y_clean, cv=5, scoring='r2')
                cv_mean = cv_scores.mean()
                
                polynomial_results[f'degree_{degree}'] = {
                    'r2_score': r2,
                    'mse': mse,
                    'cv_score': cv_mean,
                    'coefficients': model.coef_.tolist()
                }
            except Exception as e:
                polynomial_results[f'degree_{degree}'] = {'error': str(e)}
        
        # Test U-shaped relationship (quadratic)
        try:
            # Fit quadratic function: y = ax² + bx + c
            def quadratic(x, a, b, c):
                return a * x**2 + b * x + c
            
            popt, pcov = curve_fit(quadratic, X_clean.flatten(), y_clean)
            a, b, c = popt
            
            # Check if it's U-shaped (a > 0) or inverted U (a < 0)
            if a > 0:
                shape = "U-shaped"
                optimal_temp = -b / (2 * a)  # Vertex of parabola
            else:
                shape = "Inverted U-shaped"
                optimal_temp = -b / (2 * a)
            
            y_pred_quad = quadratic(X_clean.flatten(), a, b, c)
            r2_quad = r2_score(y_clean, y_pred_quad)
            
            quadratic_result = {
                'shape': shape,
                'optimal_temperature': float(optimal_temp),
                'coefficients': {'a': float(a), 'b': float(b), 'c': float(c)},
                'r2_score': r2_quad
            }
        except Exception as e:
            quadratic_result = {'error': str(e)}
        
        # Find best fitting model
        best_model = None
        best_r2 = -1
        
        for model_name, result in polynomial_results.items():
            if 'r2_score' in result and result['r2_score'] > best_r2:
                best_r2 = result['r2_score']
                best_model = model_name
        
        return {
            'polynomial_results': polynomial_results,
            'quadratic_analysis': quadratic_result,
            'best_fit': best_model,
            'r2_score': best_r2
        }
    
    def _analyze_humidity_nonlinear(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze non-linear relationships between humidity and demand."""
        X = df['humidity_percent'].values.reshape(-1, 1)
        y = df['demand_mw'].values
        
        # Remove NaN values
        mask = ~(np.isnan(X.flatten()) | np.isnan(y))
        X_clean = X[mask]
        y_clean = y[mask]
        
        if len(X_clean) < 10:
            return {'best_fit': 'insufficient_data', 'r2_score': 0}
        
        # Test different polynomial degrees
        polynomial_results = {}
        for degree in [1, 2, 3]:
            try:
                poly = PolynomialFeatures(degree=degree, include_bias=False)
                X_poly = poly.fit_transform(X_clean)
                
                model = LinearRegression()
                model.fit(X_poly, y_clean)
                y_pred = model.predict(X_poly)
                
                r2 = r2_score(y_clean, y_pred)
                polynomial_results[f'degree_{degree}'] = {
                    'r2_score': r2,
                    'coefficients': model.coef_.tolist()
                }
            except Exception as e:
                polynomial_results[f'degree_{degree}'] = {'error': str(e)}
        
        # Find best fitting model
        best_model = None
        best_r2 = -1
        
        for model_name, result in polynomial_results.items():
            if 'r2_score' in result and result['r2_score'] > best_r2:
                best_r2 = result['r2_score']
                best_model = model_name
        
        return {
            'polynomial_results': polynomial_results,
            'best_fit': best_model,
            'r2_score': best_r2
        }
    
    def _analyze_threshold_effects(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze threshold effects in weather variables."""
        threshold_analysis = {}
        
        # Temperature thresholds
        temp_thresholds = [15, 20, 25, 30, 35]  # Common temperature thresholds
        temp_effects = {}
        
        for threshold in temp_thresholds:
            below_threshold = df[df['temperature_celsius'] < threshold]
            above_threshold = df[df['temperature_celsius'] >= threshold]
            
            if len(below_threshold) > 0 and len(above_threshold) > 0:
                below_mean = below_threshold['demand_mw'].mean()
                above_mean = above_threshold['demand_mw'].mean()
                difference = above_mean - below_mean
                
                temp_effects[f'{threshold}°C'] = {
                    'below_count': len(below_threshold),
                    'above_count': len(above_threshold),
                    'below_demand_mean': below_mean,
                    'above_demand_mean': above_mean,
                    'demand_difference': difference,
                    'demand_ratio': above_mean / below_mean if below_mean > 0 else None
                }
        
        threshold_analysis['temperature'] = temp_effects
        
        # Humidity thresholds
        humidity_thresholds = [30, 40, 50, 60]
        humidity_effects = {}
        
        for threshold in humidity_thresholds:
            below_threshold = df[df['humidity_percent'] < threshold]
            above_threshold = df[df['humidity_percent'] >= threshold]
            
            if len(below_threshold) > 0 and len(above_threshold) > 0:
                below_mean = below_threshold['demand_mw'].mean()
                above_mean = above_threshold['demand_mw'].mean()
                difference = above_mean - below_mean
                
                humidity_effects[f'{threshold}%'] = {
                    'below_count': len(below_threshold),
                    'above_count': len(above_threshold),
                    'below_demand_mean': below_mean,
                    'above_demand_mean': above_mean,
                    'demand_difference': difference,
                    'demand_ratio': above_mean / below_mean if below_mean > 0 else None
                }
        
        threshold_analysis['humidity'] = humidity_effects
        
        return threshold_analysis
    
    def _analyze_piecewise_relationships(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze piecewise linear relationships."""
        piecewise_results = {}
        
        # Temperature piecewise analysis
        temp_quantiles = df['temperature_celsius'].quantile([0.33, 0.67])
        temp_low = temp_quantiles[0.33]
        temp_high = temp_quantiles[0.67]
        
        # Split data into three segments
        low_temp = df[df['temperature_celsius'] <= temp_low]
        mid_temp = df[(df['temperature_celsius'] > temp_low) & (df['temperature_celsius'] <= temp_high)]
        high_temp = df[df['temperature_celsius'] > temp_high]
        
        # Fit linear models for each segment
        segments = {
            'low_temp': (low_temp, f'≤{temp_low:.1f}°C'),
            'mid_temp': (mid_temp, f'{temp_low:.1f}°C-{temp_high:.1f}°C'),
            'high_temp': (high_temp, f'>{temp_high:.1f}°C')
        }
        
        for segment_name, (segment_data, label) in segments.items():
            if len(segment_data) > 5:
                X = segment_data['temperature_celsius'].values.reshape(-1, 1)
                y = segment_data['demand_mw'].values
                
                model = LinearRegression()
                model.fit(X, y)
                y_pred = model.predict(X)
                
                r2 = r2_score(y, y_pred)
                
                piecewise_results[segment_name] = {
                    'label': label,
                    'count': len(segment_data),
                    'slope': float(model.coef_[0]),
                    'intercept': float(model.intercept_),
                    'r2_score': r2,
                    'demand_mean': segment_data['demand_mw'].mean(),
                    'temp_mean': segment_data['temperature_celsius'].mean()
                }
        
        return piecewise_results
    
    def _create_nonlinear_plots(self, df: pd.DataFrame) -> List[str]:
        """Create non-linear analysis plots."""
        plot_files = []
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Temperature polynomial fits
        X_temp = df['temperature_celsius'].values.reshape(-1, 1)
        y = df['demand_mw'].values
        
        # Remove NaN values
        mask = ~(np.isnan(X_temp.flatten()) | np.isnan(y))
        X_temp_clean = X_temp[mask]
        y_clean = y[mask]
        
        if len(X_temp_clean) > 10:
            # Sort for plotting
            sort_idx = np.argsort(X_temp_clean.flatten())
            X_sorted = X_temp_clean[sort_idx]
            y_sorted = y_clean[sort_idx]
            
            # Plot data points
            axes[0, 0].scatter(X_sorted, y_sorted, alpha=0.6, s=20, color='blue', label='Data')
            
            # Fit and plot different polynomial degrees
            colors = ['red', 'green', 'orange', 'purple']
            for degree, color in zip([1, 2, 3, 4], colors):
                try:
                    poly = PolynomialFeatures(degree=degree, include_bias=False)
                    X_poly = poly.fit_transform(X_temp_clean)
                    
                    model = LinearRegression()
                    model.fit(X_poly, y_clean)
                    
                    # Predict for sorted values
                    X_poly_sorted = poly.transform(X_sorted)
                    y_pred = model.predict(X_poly_sorted)
                    
                    axes[0, 0].plot(X_sorted, y_pred, color=color, linewidth=2, 
                                   label=f'Degree {degree}')
                except:
                    continue
            
            axes[0, 0].set_xlabel('Temperature (°C)')
            axes[0, 0].set_ylabel('Demand (MW)')
            axes[0, 0].set_title('Temperature vs Demand: Polynomial Fits')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Humidity polynomial fits
        X_humidity = df['humidity_percent'].values.reshape(-1, 1)
        
        mask = ~(np.isnan(X_humidity.flatten()) | np.isnan(y))
        X_humidity_clean = X_humidity[mask]
        y_clean = y[mask]
        
        if len(X_humidity_clean) > 10:
            sort_idx = np.argsort(X_humidity_clean.flatten())
            X_sorted = X_humidity_clean[sort_idx]
            y_sorted = y_clean[sort_idx]
            
            axes[0, 1].scatter(X_sorted, y_sorted, alpha=0.6, s=20, color='blue', label='Data')
            
            colors = ['red', 'green', 'orange']
            for degree, color in zip([1, 2, 3], colors):
                try:
                    poly = PolynomialFeatures(degree=degree, include_bias=False)
                    X_poly = poly.fit_transform(X_humidity_clean)
                    
                    model = LinearRegression()
                    model.fit(X_poly, y_clean)
                    
                    X_poly_sorted = poly.transform(X_sorted)
                    y_pred = model.predict(X_poly_sorted)
                    
                    axes[0, 1].plot(X_sorted, y_pred, color=color, linewidth=2, 
                                   label=f'Degree {degree}')
                except:
                    continue
            
            axes[0, 1].set_xlabel('Humidity (%)')
            axes[0, 1].set_ylabel('Demand (MW)')
            axes[0, 1].set_title('Humidity vs Demand: Polynomial Fits')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Threshold effects
        temp_thresholds = [20, 25, 30]
        threshold_data = []
        threshold_labels = []
        
        for threshold in temp_thresholds:
            below = df[df['temperature_celsius'] < threshold]['demand_mw']
            above = df[df['temperature_celsius'] >= threshold]['demand_mw']
            
            if len(below) > 0 and len(above) > 0:
                threshold_data.extend([below.values, above.values])
                threshold_labels.extend([f'<{threshold}°C', f'≥{threshold}°C'])
        
        if threshold_data:
            axes[1, 0].boxplot(threshold_data, labels=threshold_labels)
            axes[1, 0].set_ylabel('Demand (MW)')
            axes[1, 0].set_title('Demand Distribution: Temperature Thresholds')
            axes[1, 0].tick_params(axis='x', rotation=45)
            axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Piecewise regression
        if len(X_temp_clean) > 10:
            # Define breakpoints
            breakpoints = [df['temperature_celsius'].quantile(0.33), 
                          df['temperature_celsius'].quantile(0.67)]
            
            # Create piecewise segments
            segments = []
            segment_labels = []
            
            for i, bp in enumerate(breakpoints):
                if i == 0:
                    segment = df[df['temperature_celsius'] <= bp]
                    label = f'≤{bp:.1f}°C'
                elif i == len(breakpoints) - 1:
                    segment = df[df['temperature_celsius'] > bp]
                    label = f'>{bp:.1f}°C'
                else:
                    prev_bp = breakpoints[i-1]
                    segment = df[(df['temperature_celsius'] > prev_bp) & 
                               (df['temperature_celsius'] <= bp)]
                    label = f'{prev_bp:.1f}°C-{bp:.1f}°C'
                
                if len(segment) > 5:
                    segments.append(segment)
                    segment_labels.append(label)
            
            # Plot each segment with its own regression line
            colors = ['red', 'green', 'blue']
            for i, (segment, label, color) in enumerate(zip(segments, segment_labels, colors)):
                X_seg = segment['temperature_celsius'].values.reshape(-1, 1)
                y_seg = segment['demand_mw'].values
                
                axes[1, 1].scatter(X_seg, y_seg, alpha=0.6, s=20, color=color, label=label)
                
                # Fit linear model for this segment
                model = LinearRegression()
                model.fit(X_seg, y_seg)
                
                # Plot regression line
                X_range = np.linspace(X_seg.min(), X_seg.max(), 100).reshape(-1, 1)
                y_pred = model.predict(X_range)
                axes[1, 1].plot(X_range, y_pred, color=color, linewidth=2)
            
            axes[1, 1].set_xlabel('Temperature (°C)')
            axes[1, 1].set_ylabel('Demand (MW)')
            axes[1, 1].set_title('Piecewise Linear Regression')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_file = self.plots_dir / "eda2b_nonlinear_analysis.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        plot_files.append(str(plot_file))
        
        return plot_files
