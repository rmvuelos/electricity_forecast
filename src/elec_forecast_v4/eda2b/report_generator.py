"""
Report Generator Module

Generates comprehensive HTML report for EDA2b - Deep Exploratory Analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime

from ..config import config


class ReportGenerator:
    """Generates comprehensive HTML report for deep exploratory analysis."""
    
    def __init__(self):
        self.reports_dir = Path(config.reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_report(self, df: pd.DataFrame, results: Dict[str, Any]) -> str:
        """
        Generate comprehensive HTML report for EDA2b.
        
        Args:
            df: DataFrame with demand and weather data
            results: Results from all deep analyses
        
        Returns:
            Path to the generated HTML report
        """
        # Convert plot paths to relative paths for HTML
        plot_files = self._collect_plot_files(results)
        relative_plot_files = []
        for plot_file in plot_files:
            plot_path = Path(plot_file)
            relative_path = plot_path.relative_to(self.reports_dir)
            relative_plot_files.append(str(relative_path))
        
        # Generate HTML content
        html_content = self._generate_html_content(df, results, relative_plot_files)
        
        # Save HTML file
        html_file = self.reports_dir / "eda2b.html"
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return str(html_file)
    
    def _collect_plot_files(self, results: Dict[str, Any]) -> List[str]:
        """Collect all plot files from analysis results."""
        plot_files = []
        
        # Collect plot files from each analysis module
        for analysis_name, analysis_results in results.items():
            if 'plot_files' in analysis_results:
                plot_files.extend(analysis_results['plot_files'])
        
        return plot_files
    
    def _generate_html_content(self, df: pd.DataFrame, results: Dict[str, Any], plot_files: List[str]) -> str:
        """Generate the complete HTML content."""
        rows, cols = df.shape
        
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>EDA2b Report - Deep Exploratory Analysis</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
                .container {{ max-width: 1600px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
                h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
                h2 {{ color: #34495e; margin-top: 30px; }}
                h3 {{ color: #2c3e50; margin-top: 20px; }}
                .summary {{ background-color: #ecf0f1; padding: 15px; border-radius: 5px; margin: 20px 0; }}
                .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
                .stat-card {{ background-color: #f8f9fa; padding: 15px; border-radius: 5px; border-left: 4px solid #3498db; }}
                .stat-card h3 {{ margin: 0 0 10px 0; color: #2c3e50; }}
                .stat-card p {{ margin: 5px 0; }}
                table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #3498db; color: white; }}
                tr:nth-child(even) {{ background-color: #f2f2f2; }}
                .plot {{ text-align: center; margin: 20px 0; }}
                .plot img {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 5px; }}
                .correlation-high {{ color: #e74c3c; font-weight: bold; }}
                .correlation-medium {{ color: #f39c12; font-weight: bold; }}
                .correlation-low {{ color: #27ae60; }}
                .insight {{ background-color: #e8f4fd; padding: 15px; border-radius: 5px; border-left: 4px solid #3498db; margin: 15px 0; }}
                .highlight {{ background-color: #fff3cd; padding: 10px; border-radius: 5px; border-left: 4px solid #ffc107; margin: 10px 0; }}
                .section {{ margin: 30px 0; padding: 20px; border: 1px solid #e9ecef; border-radius: 8px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🔬 EDA2b Report: Deep Exploratory Analysis</h1>
                
                <div class="summary">
                    <h2>📋 Dataset Overview</h2>
                    <div class="stats-grid">
                        <div class="stat-card">
                            <h3>Dimensions</h3>
                            <p><strong>{rows:,}</strong> rows × <strong>{cols}</strong> columns</p>
                        </div>
                        <div class="stat-card">
                            <h3>Time Coverage</h3>
                            <p><strong>{df['timestamp'].min()}</strong> to <strong>{df['timestamp'].max()}</strong></p>
                        </div>
                        <div class="stat-card">
                            <h3>Duration</h3>
                            <p><strong>{df['timestamp'].max() - df['timestamp'].min()}</strong></p>
                        </div>
                        <div class="stat-card">
                            <h3>Analysis Date</h3>
                            <p><strong>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</strong></p>
                        </div>
                    </div>
                </div>
        """
        
        # Conditional Analysis Section
        if 'conditional_analysis' in results:
            html_content += self._generate_conditional_analysis_section(results['conditional_analysis'])
        
        # Interaction Analysis Section
        if 'interaction_analysis' in results:
            html_content += self._generate_interaction_analysis_section(results['interaction_analysis'])
        
        # Extended Lag Analysis Section
        if 'extended_lag_analysis' in results:
            html_content += self._generate_extended_lag_section(results['extended_lag_analysis'])
        
        # Non-linear Analysis Section
        if 'nonlinear_analysis' in results:
            html_content += self._generate_nonlinear_analysis_section(results['nonlinear_analysis'])
        
        # Advanced Seasonality Section
        if 'advanced_seasonality' in results:
            html_content += self._generate_advanced_seasonality_section(results['advanced_seasonality'])
        
        # Feature Validation Section
        if 'feature_validation' in results:
            html_content += self._generate_feature_validation_section(results['feature_validation'])
        
        # Visualizations Section
        if plot_files:
            html_content += self._generate_visualizations_section(plot_files)
        
        # Recommendations Section
        html_content += self._generate_recommendations_section(results)
        
        # Close HTML
        html_content += """
            </div>
        </body>
        </html>
        """
        
        return html_content
    
    def _generate_conditional_analysis_section(self, results: Dict[str, Any]) -> str:
        """Generate conditional analysis section."""
        html = """
            <div class="section">
                <h2>📊 Conditional Analysis</h2>
                <div class="insight">
                    <h3>Key Findings:</h3>
                    <p>This analysis explores how the relationship between weather variables and electricity demand changes under different conditions (weekday/weekend, peak/off-peak, day/night).</p>
                </div>
        """
        
        # Weekday vs Weekend differences
        if 'weekday_weekend_differences' in results:
            diff = results['weekday_weekend_differences']
            html += f"""
                <h3>Weekday vs Weekend Analysis</h3>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                        <th>Interpretation</th>
                    </tr>
                    <tr>
                        <td>Demand Difference</td>
                        <td>{diff['demand_diff']:.1f} MW</td>
                        <td>Weekday demand is {diff['demand_diff']:.1f} MW higher than weekend demand</td>
                    </tr>
                    <tr>
                        <td>Temperature Effect Difference</td>
                        <td>{diff['temp_effect_diff']:.3f}</td>
                        <td>Temperature has a {abs(diff['temp_effect_diff']):.3f} {'stronger' if diff['temp_effect_diff'] > 0 else 'weaker'} effect on weekdays</td>
                    </tr>
                    <tr>
                        <td>Weekday Count</td>
                        <td>{diff['weekday_count']}</td>
                        <td>Number of weekday observations</td>
                    </tr>
                    <tr>
                        <td>Weekend Count</td>
                        <td>{diff['weekend_count']}</td>
                        <td>Number of weekend observations</td>
                    </tr>
                </table>
            """
        
        # Peak vs Off-peak differences
        if 'peak_offpeak_differences' in results:
            diff = results['peak_offpeak_differences']
            html += f"""
                <h3>Peak vs Off-peak Analysis</h3>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                        <th>Interpretation</th>
                    </tr>
                    <tr>
                        <td>Demand Difference</td>
                        <td>{diff['demand_diff']:.1f} MW</td>
                        <td>Peak hour demand is {diff['demand_diff']:.1f} MW higher than off-peak</td>
                    </tr>
                    <tr>
                        <td>Temperature Effect Difference</td>
                        <td>{diff['temp_effect_diff']:.3f}</td>
                        <td>Temperature has a {abs(diff['temp_effect_diff']):.3f} {'stronger' if diff['temp_effect_diff'] > 0 else 'weaker'} effect during peak hours</td>
                    </tr>
                </table>
            """
        
        html += "</div>"
        return html
    
    def _generate_interaction_analysis_section(self, results: Dict[str, Any]) -> str:
        """Generate interaction analysis section."""
        html = """
            <div class="section">
                <h2>🔄 Interaction Analysis</h2>
                <div class="insight">
                    <h3>Key Findings:</h3>
                    <p>This analysis explores how weather variables interact with each other to influence electricity demand, including extreme conditions and multi-variable effects.</p>
                </div>
        """
        
        # Temperature-Humidity interaction
        if 'temp_humidity_interaction' in results:
            interaction = results['temp_humidity_interaction']
            html += f"""
                <h3>Temperature-Humidity Interaction</h3>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                        <th>Interpretation</th>
                    </tr>
                    <tr>
                        <td>Interaction Correlation</td>
                        <td>{interaction['correlation']:.3f}</td>
                        <td>Strength of temperature-humidity interaction effect</td>
                    </tr>
                    <tr>
                        <td>P-value</td>
                        <td>{interaction['p_value']:.3e}</td>
                        <td>Statistical significance of the interaction</td>
                    </tr>
                </table>
            """
        
        # Extreme conditions
        if 'extreme_conditions' in results:
            extremes = results['extreme_conditions']
            if 'single_extremes' in extremes:
                html += """
                    <h3>Extreme Weather Conditions</h3>
                    <table>
                        <tr>
                            <th>Condition</th>
                            <th>Count</th>
                            <th>Demand Mean (MW)</th>
                            <th>Demand Difference (MW)</th>
                        </tr>
                """
                
                for condition, data in extremes['single_extremes'].items():
                    html += f"""
                        <tr>
                            <td>{condition.replace('_', ' ').title()}</td>
                            <td>{data['count']}</td>
                            <td>{data['demand_mean']:.1f}</td>
                            <td>{data['demand_difference']:.1f}</td>
                        </tr>
                    """
                
                html += "</table>"
        
        html += "</div>"
        return html
    
    def _generate_extended_lag_section(self, results: Dict[str, Any]) -> str:
        """Generate extended lag analysis section."""
        html = """
            <div class="section">
                <h2>⏰ Extended Lag Analysis</h2>
                <div class="insight">
                    <h3>Key Findings:</h3>
                    <p>This analysis explores lag effects beyond the standard 6-hour window, including extended demand auto-correlation and delayed weather impacts.</p>
                </div>
        """
        
        # Extended demand auto-correlation
        if 'extended_demand_autocorr' in results:
            autocorr = results['extended_demand_autocorr']
            html += f"""
                <h3>Extended Demand Auto-correlation</h3>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                        <th>Interpretation</th>
                    </tr>
                    <tr>
                        <td>Optimal Lag</td>
                        <td>{autocorr['optimal_lag']} hours</td>
                        <td>Best lag for demand forecasting</td>
                    </tr>
                    <tr>
                        <td>24h Auto-correlation</td>
                        <td>{autocorr['daily_autocorr'].get('24h', 'N/A')}</td>
                        <td>Daily pattern strength</td>
                    </tr>
                    <tr>
                        <td>48h Auto-correlation</td>
                        <td>{autocorr['daily_autocorr'].get('48h', 'N/A')}</td>
                        <td>Two-day pattern strength</td>
                    </tr>
                </table>
            """
        
        # Optimal lags for weather variables
        if 'extended_weather_crosscorr' in results:
            crosscorr = results['extended_weather_crosscorr']
            if 'optimal_lags' in crosscorr:
                html += """
                    <h3>Optimal Weather Lags</h3>
                    <table>
                        <tr>
                            <th>Weather Variable</th>
                            <th>Optimal Lag</th>
                            <th>Interpretation</th>
                        </tr>
                """
                
                for var, lag in crosscorr['optimal_lags'].items():
                    html += f"""
                        <tr>
                            <td>{var.replace('_', ' ').title()}</td>
                            <td>{lag}</td>
                            <td>Best lag for {var} forecasting</td>
                        </tr>
                    """
                
                html += "</table>"
        
        html += "</div>"
        return html
    
    def _generate_nonlinear_analysis_section(self, results: Dict[str, Any]) -> str:
        """Generate non-linear analysis section."""
        html = """
            <div class="section">
                <h2>📈 Non-linear Analysis</h2>
                <div class="insight">
                    <h3>Key Findings:</h3>
                    <p>This analysis tests for non-linear relationships between weather variables and demand, including U-shaped effects, thresholds, and piecewise relationships.</p>
                </div>
        """
        
        # Temperature curves
        if 'temperature_curves' in results:
            curves = results['temperature_curves']
            html += f"""
                <h3>Temperature Non-linear Relationships</h3>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                        <th>Interpretation</th>
                    </tr>
                    <tr>
                        <td>Best Fitting Model</td>
                        <td>{curves['best_fit']}</td>
                        <td>Optimal polynomial degree for temperature</td>
                    </tr>
                    <td>R² Score</td>
                    <td>{curves['r2_score']:.3f}</td>
                    <td>Model fit quality</td>
                </tr>
            """
            
            if 'quadratic_analysis' in curves and 'shape' in curves['quadratic_analysis']:
                quad = curves['quadratic_analysis']
                html += f"""
                    <tr>
                        <td>Quadratic Shape</td>
                        <td>{quad['shape']}</td>
                        <td>Type of non-linear relationship</td>
                    </tr>
                    <tr>
                        <td>Optimal Temperature</td>
                        <td>{quad.get('optimal_temperature', 'N/A')}</td>
                        <td>Temperature at peak/trough of relationship</td>
                    </tr>
                """
            
            html += "</table>"
        
        # Threshold effects
        if 'threshold_effects' in results:
            thresholds = results['threshold_effects']
            if 'temperature' in thresholds:
                html += """
                    <h3>Temperature Threshold Effects</h3>
                    <table>
                        <tr>
                            <th>Threshold</th>
                            <th>Below Count</th>
                            <th>Above Count</th>
                            <th>Demand Difference (MW)</th>
                        </tr>
                """
                
                for threshold, data in list(thresholds['temperature'].items())[:5]:  # Show top 5
                    html += f"""
                        <tr>
                            <td>{threshold}</td>
                            <td>{data['below_count']}</td>
                            <td>{data['above_count']}</td>
                            <td>{data['demand_difference']:.1f}</td>
                        </tr>
                    """
                
                html += "</table>"
        
        html += "</div>"
        return html
    
    def _generate_advanced_seasonality_section(self, results: Dict[str, Any]) -> str:
        """Generate advanced seasonality section."""
        html = """
            <div class="section">
                <h2>📅 Advanced Seasonality Analysis</h2>
                <div class="insight">
                    <h3>Key Findings:</h3>
                    <p>This analysis performs joint seasonality decomposition and compares seasonal patterns between demand and weather variables.</p>
                </div>
        """
        
        # Seasonal correlations
        if 'joint_decomposition' in results and 'seasonal_correlations' in results['joint_decomposition']:
            seasonal_corr = results['joint_decomposition']['seasonal_correlations']
            html += """
                <h3>Seasonal Correlations</h3>
                <table>
                    <tr>
                        <th>Variable Pair</th>
                        <th>Correlation</th>
                        <th>P-value</th>
                        <th>Interpretation</th>
                    </tr>
            """
            
            for pair, data in seasonal_corr.items():
                html += f"""
                    <tr>
                        <td>{pair.replace('_', ' ').title()}</td>
                        <td>{data['correlation']:.3f}</td>
                        <td>{data['p_value']:.3e}</td>
                        <td>Seasonal pattern {'correlation' if abs(data['correlation']) > 0.3 else 'independence'}</td>
                    </tr>
                """
            
            html += "</table>"
        
        # Seasonal patterns
        if 'seasonal_patterns' in results:
            patterns = results['seasonal_patterns']
            if 'peak_analysis' in patterns:
                html += """
                    <h3>Peak Hour Analysis</h3>
                    <table>
                        <tr>
                            <th>Variable</th>
                            <th>Peak Hour</th>
                            <th>Trough Hour</th>
                            <th>Amplitude</th>
                        </tr>
                """
                
                for var, data in patterns['peak_analysis'].items():
                    html += f"""
                        <tr>
                            <td>{var.replace('_', ' ').title()}</td>
                            <td>{data['peak_hour']}:00</td>
                            <td>{data['trough_hour']}:00</td>
                            <td>{data['amplitude']:.2f}</td>
                        </tr>
                    """
                
                html += "</table>"
        
        html += "</div>"
        return html
    
    def _generate_feature_validation_section(self, results: Dict[str, Any]) -> str:
        """Generate feature validation section."""
        html = """
            <div class="section">
                <h2>🎯 Feature Validation</h2>
                <div class="insight">
                    <h3>Key Findings:</h3>
                    <p>This analysis validates and enhances feature importance using multiple methods including interactions, lagged features, and permutation importance.</p>
                </div>
        """
        
        # Enhanced importance
        if 'enhanced_importance' in results:
            enhanced = results['enhanced_importance']
            html += f"""
                <h3>Enhanced Feature Importance</h3>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                        <th>Interpretation</th>
                    </tr>
                    <tr>
                        <td>Top Feature</td>
                        <td>{enhanced['top_feature']}</td>
                        <td>Most important enhanced feature</td>
                    </tr>
                    <tr>
                        <td>Improvement</td>
                        <td>{enhanced['improvement']:.1%}</td>
                        <td>Improvement over baseline features</td>
                    </tr>
                    <tr>
                        <td>Feature Count</td>
                        <td>{enhanced['feature_count']}</td>
                        <td>Total number of enhanced features</td>
                    </tr>
                </table>
            """
        
        # Permutation importance
        if 'permutation_importance' in results:
            perm = results['permutation_importance']
            html += f"""
                <h3>Permutation Importance</h3>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                        <th>Interpretation</th>
                    </tr>
                    <tr>
                        <td>CV Score (Mean)</td>
                        <td>{perm['cv_score_mean']:.3f}</td>
                        <td>Cross-validation performance</td>
                    </tr>
                    <tr>
                        <td>CV Score (Std)</td>
                        <td>{perm['cv_score_std']:.3f}</td>
                        <td>Performance stability</td>
                    </tr>
                    <tr>
                        <td>Feature Count</td>
                        <td>{perm['feature_count']}</td>
                        <td>Total features analyzed</td>
                    </tr>
                </table>
            """
        
        html += "</div>"
        return html
    
    def _generate_visualizations_section(self, plot_files: List[str]) -> str:
        """Generate visualizations section."""
        html = """
            <div class="section">
                <h2>📈 Visualizations</h2>
        """
        
        plot_names = {
            'eda2b_conditional_plots.png': 'Conditional Analysis: Weekday/Weekend and Peak/Off-peak Patterns',
            'eda2b_conditional_correlations.png': 'Conditional Correlation Matrices',
            'eda2b_interaction_analysis.png': 'Interaction Analysis: Temperature-Humidity Effects',
            'eda2b_extended_lag_analysis.png': 'Extended Lag Analysis: Auto-correlation and Cross-correlations',
            'eda2b_nonlinear_analysis.png': 'Non-linear Analysis: Polynomial Fits and Thresholds',
            'eda2b_joint_decomposition.png': 'Joint Seasonality Decomposition',
            'eda2b_advanced_seasonality.png': 'Advanced Seasonality: Multi-period Patterns',
            'eda2b_feature_validation.png': 'Feature Validation: Importance Comparison'
        }
        
        for plot_file in plot_files:
            plot_name = plot_names.get(Path(plot_file).name, Path(plot_file).stem.replace('_', ' ').title())
            html += f"""
            <div class="plot">
                <h3>{plot_name}</h3>
                <img src="{plot_file}" alt="{plot_name}">
            </div>
            """
        
        html += "</div>"
        return html
    
    def _generate_recommendations_section(self, results: Dict[str, Any]) -> str:
        """Generate recommendations section."""
        html = """
            <div class="section">
                <h2>💡 Recommendations for Feature Engineering</h2>
                <div class="highlight">
                    <h3>Based on this deep analysis, consider the following enhanced features:</h3>
                    <ul>
                        <li><strong>Conditional Features:</strong> Separate models or features for weekday/weekend, peak/off-peak periods</li>
                        <li><strong>Interaction Features:</strong> Temperature-humidity interactions, temperature-squared terms</li>
                        <li><strong>Extended Lag Features:</strong> Demand lags up to 24h, weather lags up to 12h</li>
                        <li><strong>Non-linear Features:</strong> Polynomial temperature terms, threshold indicators</li>
                        <li><strong>Seasonal Features:</strong> Hour-of-day, day-of-week, seasonal decomposition components</li>
                        <li><strong>Extreme Weather Features:</strong> Indicators for heat waves, cold spells, high humidity</li>
                        <li><strong>Multi-variable Features:</strong> Combined weather condition indicators</li>
                    </ul>
                </div>
                
                <div class="insight">
                    <h3>Modeling Strategy:</h3>
                    <ul>
                        <li>Use ensemble methods that can capture non-linear relationships</li>
                        <li>Consider separate models for different time periods (weekday/weekend)</li>
                        <li>Include interaction terms in linear models</li>
                        <li>Use feature selection based on permutation importance</li>
                        <li>Validate feature stability across different time periods</li>
                    </ul>
                </div>
            </div>
        """
        
        return html
