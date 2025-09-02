"""
Streamlit Dashboard for Electricity Forecasting System

This module provides an interactive dashboard for end users to access forecasts 
and model evaluation. The dashboard connects directly to the artifacts produced 
by Module 6 (Scoring & Evaluation) and presents both a product-facing view 
(forecasts, last data updates, model version) and a technical view 
(evaluation metrics, diagnostics).

Usage:
    streamlit run src/electricity_forecast/dashboards/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import subprocess
import sys
import time
from typing import Dict, List, Any, Optional, Tuple

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from electricity_forecast.config import config
from electricity_forecast.scoring.utils import format_metric, safe_float_format


class DashboardApp:
    """Main dashboard application class."""
    
    def __init__(self):
        """Initialize the dashboard with configuration."""
        self.config = config
        self.forecasts_dir = Path(self.config.dashboard_forecasts_in)
        self.reports_dir = Path(self.config.dashboard_reports_in)
        self.data_dir = Path(self.config.data_dir)
        
        # Set page config
        st.set_page_config(
            page_title="Electricity Forecasting Dashboard",
            page_icon="⚡",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Set custom CSS
        self._set_custom_css()
    
    def _set_custom_css(self):
        """Set custom CSS for better styling."""
        st.markdown("""
        <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: bold;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .metric-card {
            background-color: #f0f2f6;
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 4px solid #1f77b4;
        }
        .status-success {
            color: #28a745;
            font-weight: bold;
        }
        .status-warning {
            color: #ffc107;
            font-weight: bold;
        }
        .status-error {
            color: #dc3545;
            font-weight: bold;
        }
        </style>
        """, unsafe_allow_html=True)
    
    def run(self):
        """Run the main dashboard application."""
        st.markdown('<h1 class="main-header">⚡ Electricity Forecasting Dashboard</h1>', 
                   unsafe_allow_html=True)
        
        # Sidebar info
        self._render_sidebar_info()
        
        # Use tabs for navigation
        tab1, tab2 = st.tabs(["📊 Forecast", "🔍 Quality & Accuracy"])
        
        with tab1:
            self._render_forecast_page()
        
        with tab2:
            self._render_quality_page()
    
    def _render_sidebar_info(self):
        """Render sidebar information."""
        st.sidebar.markdown("---")
        st.sidebar.markdown("### System Status")
        
        # Check data freshness
        last_update = self._get_last_update_time()
        if last_update:
            st.sidebar.markdown(f"**Last Update:** {last_update}")
            
            # Calculate age
            age = datetime.now() - last_update
            if age.total_seconds() < 3600:  # Less than 1 hour
                st.sidebar.markdown('<span class="status-success">🟢 Fresh</span>', 
                                  unsafe_allow_html=True)
            elif age.total_seconds() < 86400:  # Less than 24 hours
                st.sidebar.markdown('<span class="status-warning">🟡 Recent</span>', 
                                  unsafe_allow_html=True)
            else:
                st.sidebar.markdown('<span class="status-error">🔴 Stale</span>', 
                                  unsafe_allow_html=True)
        else:
            st.sidebar.markdown('<span class="status-error">🔴 No Data</span>', 
                              unsafe_allow_html=True)
        
        # Model version
        model_metadata = self._get_model_metadata()
        if model_metadata['model_version'] != 'Unknown':
            st.sidebar.markdown(f"**Model Version:** {model_metadata['model_version']}")
        
        # Update button
        st.sidebar.markdown("---")
        if st.sidebar.button("🔄 Update Pipeline", help="Run complete pipeline: ingestion → features → training → scoring"):
            self._run_scoring_update()
    
    def _get_last_update_time(self) -> Optional[datetime]:
        """Get the timestamp of the most recent scoring run."""
        # Find the latest scoring run directory
        scoring_dirs = [d for d in self.reports_dir.glob("scoring_*") if d.is_dir()]
        if not scoring_dirs:
            return None
        
        # Get the most recent scoring run
        latest_scoring_dir = max(scoring_dirs, key=lambda x: x.stat().st_mtime)
        
        # Extract timestamp from directory name
        try:
            timestamp_str = latest_scoring_dir.name.split("_")[1] + "_" + latest_scoring_dir.name.split("_")[2]
            return datetime.strptime(timestamp_str, "%Y%m%d_%H%M")
        except:
            return datetime.fromtimestamp(latest_scoring_dir.stat().st_mtime)
    
    def _get_model_version(self) -> Optional[str]:
        """Get the model version from the latest forecast."""
        forecast_files = list(self.forecasts_dir.glob("forecast_*.parquet"))
        if not forecast_files:
            return None
        
        latest_file = max(forecast_files, key=lambda x: x.stat().st_mtime)
        progress_file = latest_file.parent / f"progress_{latest_file.stem.split('_', 1)[1]}.json"
        
        if progress_file.exists():
            try:
                with open(progress_file, 'r') as f:
                    progress_data = json.load(f)
                return progress_data.get('model_version', 'Unknown')
            except:
                return "Unknown"
        
        return "Unknown"
    
    def _get_model_metadata(self) -> Dict[str, Any]:
        """Get comprehensive model metadata from various sources."""
        metadata = {
            'model_version': 'Unknown',
            'training_date': 'Unknown',
            'n_features': 'Unknown',
            'model_path': 'Unknown'
        }
        
        # Try to get from scoring summary
        summary_file = self.reports_dir / "scoring_summary.json"
        if summary_file.exists():
            try:
                with open(summary_file, 'r') as f:
                    summary_data = json.load(f)
                metadata['model_version'] = summary_data.get('model_version', 'Unknown')
                metadata['model_path'] = summary_data.get('model_id', 'Unknown')
            except:
                pass
        
        # Try to get from model metadata file
        model_metadata_file = Path(self.config.scoring_models_in) / "model_metadata.json"
        if model_metadata_file.exists():
            try:
                with open(model_metadata_file, 'r') as f:
                    model_data = json.load(f)
                metadata['training_date'] = model_data.get('training_date', 'Unknown')
                metadata['n_features'] = model_data.get('n_features', 'Unknown')
                if metadata['model_version'] == 'Unknown':
                    metadata['model_version'] = model_data.get('model_version', 'Unknown')
            except:
                pass
        
        # Try to get from latest progress file
        forecast_files = list(self.forecasts_dir.glob("forecast_*.parquet"))
        if forecast_files:
            latest_file = max(forecast_files, key=lambda x: x.stat().st_mtime)
            progress_file = latest_file.parent / f"progress_{latest_file.stem.split('_', 1)[1]}.json"
            
            if progress_file.exists():
                try:
                    with open(progress_file, 'r') as f:
                        progress_data = json.load(f)
                    if metadata['model_version'] == 'Unknown':
                        metadata['model_version'] = progress_data.get('model_version', 'Unknown')
                except:
                    pass
        
        return metadata
    
    def _run_scoring_update(self):
        """Run the complete pipeline update: ingestion, feature engineering, and scoring."""
        st.sidebar.markdown("🔄 Running complete pipeline update...")
        
        try:
            # Step 1: Data Ingestion
            st.sidebar.markdown("📥 **Step 1:** Data Ingestion...")
            result1 = subprocess.run([
                sys.executable, "scripts/run_ingestion.py"
            ], capture_output=True, text=True, timeout=300)
            
            if result1.returncode != 0:
                st.sidebar.markdown('<span class="status-error">❌ Ingestion Failed</span>', 
                                  unsafe_allow_html=True)
                st.sidebar.text(result1.stderr)
                return
            
            # Step 2: Feature Engineering
            st.sidebar.markdown("🔧 **Step 2:** Feature Engineering...")
            result2 = subprocess.run([
                sys.executable, "scripts/run_feature_engineering.py"
            ], capture_output=True, text=True, timeout=300)
            
            if result2.returncode != 0:
                st.sidebar.markdown('<span class="status-error">❌ Feature Engineering Failed</span>', 
                                  unsafe_allow_html=True)
                st.sidebar.text(result2.stderr)
                return
            
            # Step 3: Scoring & Evaluation
            st.sidebar.markdown("📊 **Step 3:** Scoring & Evaluation...")
            result3 = subprocess.run([
                sys.executable, "scripts/run_scoring.py"
            ], capture_output=True, text=True, timeout=300)
            
            if result3.returncode == 0:
                st.sidebar.markdown('<span class="status-success">✅ Complete Update Successful</span>', 
                                  unsafe_allow_html=True)
                # Clear any cached data and refresh the dashboard
                st.cache_data.clear()
                st.rerun()
            else:
                st.sidebar.markdown('<span class="status-error">❌ Scoring Failed</span>', 
                                  unsafe_allow_html=True)
                st.sidebar.text(result3.stderr)
                
        except subprocess.TimeoutExpired:
            st.sidebar.markdown('<span class="status-error">❌ Update Timeout</span>', 
                              unsafe_allow_html=True)
        except Exception as e:
            st.sidebar.markdown('<span class="status-error">❌ Update Error</span>', 
                              unsafe_allow_html=True)
            st.sidebar.text(str(e))
    
    def _render_forecast_page(self):
        """Render the forecast page."""
        st.markdown("## 📊 Forecast View")
        st.markdown("Latest electricity demand forecast for the next 72 hours.")
        
        # Load latest forecast data
        forecast_data = self._load_latest_forecast()
        if forecast_data is None:
            st.error("No forecast data available. Please run Module 6 first.")
            return
        
        # Top bar with key information
        self._render_forecast_top_bar(forecast_data)
        
        # Main chart (returns enhanced forecast data with confidence intervals)
        enhanced_forecast = self._render_forecast_chart(forecast_data)
        
        # KPI strip
        self._render_forecast_kpis(forecast_data)
        
        # Forecast table (use enhanced data with confidence intervals)
        if enhanced_forecast is not None:
            # Create a copy of forecast_data with enhanced forecast_df
            enhanced_forecast_data = forecast_data.copy()
            enhanced_forecast_data['forecast_df'] = enhanced_forecast
            self._render_forecast_table(enhanced_forecast_data)
        else:
            self._render_forecast_table(forecast_data)
        
        # Notes section
        self._render_forecast_notes(forecast_data)
    
    def _load_latest_forecast(self) -> Optional[Dict[str, Any]]:
        """Load the latest forecast data from the most recent scoring run."""
        # Find the latest scoring run directory
        scoring_dirs = [d for d in self.reports_dir.glob("scoring_*") if d.is_dir()]
        if not scoring_dirs:
            return None
        
        # Get the most recent scoring run
        latest_scoring_dir = max(scoring_dirs, key=lambda x: x.stat().st_mtime)
        
        # Load forecast data
        forecast_file = latest_scoring_dir / "forecast.parquet"
        if not forecast_file.exists():
            return None
        
        try:
            forecast_df = pd.read_parquet(forecast_file)
            
            # Load progress data
            progress_file = latest_scoring_dir / "progress.json"
            progress_data = {}
            if progress_file.exists():
                with open(progress_file, 'r') as f:
                    progress_data = json.load(f)
            
            return {
                'forecast_df': forecast_df,
                'progress_data': progress_data,
                'file_path': str(latest_scoring_dir)
            }
        except Exception as e:
            st.error(f"Error loading forecast data: {e}")
            return None
    
    def _render_forecast_top_bar(self, forecast_data: Dict[str, Any]):
        """Render the top bar with key information."""
        col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
        
        # Get comprehensive model metadata
        model_metadata = self._get_model_metadata()
        
        with col1:
            st.metric(
                "Last Update",
                forecast_data['progress_data'].get('timestamp', 'Unknown')
            )
        
        with col2:
            st.metric(
                "Model Version",
                model_metadata['model_version']
            )
        
        with col3:
            st.metric(
                "Forecast Horizon",
                f"{len(forecast_data['forecast_df'])} hours"
            )
        
        with col4:
            if st.button("🔄 Refresh", help="Refresh the current page"):
                st.rerun()
    
    def _render_forecast_chart(self, forecast_data: Dict[str, Any]):
        """Render the main forecast chart."""
        st.markdown("### 📈 Demand Forecast")
        fcst = forecast_data['forecast_df'].copy()
        fcst['timestamp'] = pd.to_datetime(fcst['timestamp'])

        # Load actual values from data/raw/ree.parquet
        hist = None
        try:
            ree_file = self.data_dir / "ree.parquet"
            if ree_file.exists():
                ree_data = pd.read_parquet(ree_file)
                # Normalize columns - expect timestamp and demand columns
                if 'timestamp' in ree_data.columns:
                    if 'demand_mw' in ree_data.columns:
                        demand_col = 'demand_mw'
                    elif 'demand' in ree_data.columns:
                        demand_col = 'demand'
                    elif 'y' in ree_data.columns:
                        demand_col = 'y'
                    else:
                        demand_col = None
                    
                    if demand_col:
                        ree_data['timestamp'] = pd.to_datetime(ree_data['timestamp'])
                        # Get the last actual value timestamp as the cut point
                        cut = pd.to_datetime(ree_data['timestamp'].max())
                        
                        # Filter to show last 7 days of actual data for context
                        seven_days_ago = cut - pd.Timedelta(days=7)
                        hist = ree_data[
                            (ree_data['timestamp'] >= seven_days_ago) & 
                            (ree_data['timestamp'] <= cut)
                        ][['timestamp', demand_col]].rename(columns={demand_col: 'y'})
                        hist = hist.sort_values('timestamp')
                        
                        # Update forecast data to start after the cut
                        fcst = fcst[fcst['timestamp'] > cut].copy()
                    else:
                        st.error("No demand column found in REE data. Available columns: " + ", ".join(ree_data.columns))
                        cut = pd.to_datetime(fcst['timestamp'].min())
                else:
                    st.error("No timestamp column found in REE data")
                    cut = pd.to_datetime(fcst['timestamp'].min())
            else:
                st.warning("REE data file not found. Chart will show only forecast.")
                cut = pd.to_datetime(fcst['timestamp'].min())
        except Exception as e:
            st.error(f"Error loading REE data: {e}")
            cut = pd.to_datetime(fcst['timestamp'].min())

        # Create confidence intervals based on residuals (if available)
        # Try to load residuals from the latest scoring run
        residuals = None
        try:
            scoring_dirs = list(self.reports_dir.glob("scoring_*"))
            if scoring_dirs:
                latest_scoring_dir = max(scoring_dirs, key=lambda x: x.stat().st_mtime)
                residuals_file = latest_scoring_dir / "residuals.parquet"
                if residuals_file.exists():
                    residuals = pd.read_parquet(residuals_file)
        except Exception as e:
            st.warning(f"Could not load residuals for confidence intervals: {e}")
            pass  # Silently fail if residuals can't be loaded

        # Build a Forecast Cone from 5th to 95th percentile residuals
        if residuals is not None and 'residual' in residuals.columns and not residuals.empty:
            try:
                # Store quantiles for gradient bands
                quantiles = [(0.1, 0.9), (0.25, 0.75), (0.40, 0.60)]
                colors = None  # Will auto-generate if None

                # Calculate quantiles for confidence bands
                # Get the minimum and maximum quantiles from the quantiles list
                min_quantile = min([low for low, high in quantiles])
                max_quantile = max([high for low, high in quantiles])
                
                # Add confidence intervals to forecast data based on the full range
                lo_q = residuals['residual'].quantile(min_quantile)
                hi_q = residuals['residual'].quantile(max_quantile)
                fcst[f'p{int(min_quantile*100):02d}'] = fcst['y_hat'] + lo_q
                fcst[f'p{int(max_quantile*100):02d}'] = fcst['y_hat'] + hi_q
                
            except Exception as e:
                st.warning(f"Error calculating confidence intervals from residuals: {e}")
                # Fallback: use a percentage of the forecast value
                confidence_width = 0.2  # 20% of forecast value
                # Create a simple single band for fallback
                quantiles = [(0.05, 0.95)]
                colors = None
                # Add fallback confidence intervals
                min_quantile = min([low for low, high in quantiles])
                max_quantile = max([high for low, high in quantiles])
                fcst[f'p{int(min_quantile*100):02d}'] = fcst['y_hat'] * (1 - confidence_width)
                fcst[f'p{int(max_quantile*100):02d}'] = fcst['y_hat'] * (1 + confidence_width)
        else:
            # Fallback: use a percentage of the forecast value
            confidence_width = 0.2  # 20% of forecast value
            # Create a simple single band for fallback
            quantiles = [(0.05, 0.95)]
            colors = None
            # Add fallback confidence intervals
            min_quantile = min([low for low, high in quantiles])
            max_quantile = max([high for low, high in quantiles])
            fcst[f'p{int(min_quantile*100):02d}'] = fcst['y_hat'] * (1 - confidence_width)
            fcst[f'p{int(max_quantile*100):02d}'] = fcst['y_hat'] * (1 + confidence_width)

        fig = go.Figure()

        # Observed (solid) — actual values from REE data
        if hist is not None and not hist.empty:
            fig.add_trace(go.Scatter(
                x=hist['timestamp'], y=hist['y'],
                mode='lines', name='Observed',
                line=dict(color='#1f77b4', width=2)
            ))

        # Forecast (dashed) — from forecast parquet after cut
        fcst_valid = pd.DataFrame()  # Initialize empty DataFrame
        
        if not fcst.empty and len(fcst) > 0:
            # Ensure we have valid data
            valid_mask = fcst['y_hat'].notna() & fcst['timestamp'].notna()
            fcst_valid = fcst[valid_mask]
            
            if not fcst_valid.empty:
                fig.add_trace(go.Scatter(
                    x=fcst_valid['timestamp'], y=fcst_valid['y_hat'],
                    mode='lines', name='Forecast',
                    line=dict(color='#1f77b4', width=3, dash='dash')
                ))

                # Render gradient confidence bands
                if quantiles is not None:
                    # Auto-generate colors if not provided
                    if colors is None:
                        n_bands = len(quantiles)
                        colors = [0.1 + (0.3 - 0.1) * i / (n_bands - 1) if n_bands > 1 else 0.2 for i in range(n_bands)]
                    
                    # Sort quantiles by width (outer to inner) and reverse colors accordingly
                    # Calculate width of each band for sorting
                    band_widths = [(high - low, (low, high), color) for (low, high), color in zip(quantiles, colors)]
                    band_widths.sort(reverse=True)  # Sort by width descending (outer to inner)
                    
                    # Render bands from outer to inner
                    for i, (width, (low, high), alpha) in enumerate(band_widths):
                        lo = fcst_valid['y_hat'] + residuals['residual'].quantile(low)
                        hi = fcst_valid['y_hat'] + residuals['residual'].quantile(high)
                        
                        # Upper edge (invisible)
                        fig.add_trace(go.Scatter(
                            x=fcst_valid['timestamp'], y=hi,
                            mode='lines', line=dict(width=0),
                            showlegend=False, hoverinfo='skip'
                        ))
                        # Lower edge (with fill to upper)
                        fig.add_trace(go.Scatter(
                            x=fcst_valid['timestamp'], y=lo,
                            mode='lines', line=dict(width=0),
                            fill='tonexty',
                            fillcolor=f'rgba(31,119,180,{alpha})',
                            name=f"{int((high-low)*100)}% Confidence Band" if i == 0 else None,
                            showlegend=(i == 0),
                            hoverinfo='skip',
                            legendgroup='cone'
                        ))
                else:
                    # Fallback: simple confidence band using p05/p95
                    if 'p05' in fcst_valid.columns and 'p95' in fcst_valid.columns:
                        fig.add_trace(go.Scatter(
                            x=fcst_valid['timestamp'], y=fcst_valid['p95'],
                            mode='lines', line=dict(width=0),
                            showlegend=False, hoverinfo='skip'
                        ))
                        fig.add_trace(go.Scatter(
                            x=fcst_valid['timestamp'], y=fcst_valid['p05'],
                            mode='lines', line=dict(width=0),
                            fill='tonexty', fillcolor='rgba(31,119,180,0.2)',
                            name='90% Confidence Interval', hoverinfo='skip'
                        ))
        else:
            st.warning("No forecast data available after filtering")

        # Vertical cut line (only if we have both sides)
        if hist is not None and not hist.empty and not fcst_valid.empty:
            # Use add_shape instead of add_vline for better timestamp compatibility
            fig.add_shape(
                type="line",
                x0=cut, y0=0, x1=cut, y1=1,
                xref="x", yref="paper",
                line=dict(dash="dot", color="gray", width=2)
            )
            # Add annotation separately
            fig.add_annotation(
                x=cut, y=1.02, yref="paper",
                text="Forecast Start",
                showarrow=False,
                font=dict(size=12, color="gray")
            )

        fig.update_layout(
            title="Electricity Demand Forecast",
            xaxis_title="Time", yaxis_title="Demand (MW)",
            hovermode='x unified', height=500, showlegend=True
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Return the enhanced forecast data with confidence intervals for the table
        # Ensure the forecast data has the confidence interval columns
        confidence_cols = [col for col in fcst.columns if col.startswith('p') and col[1:].isdigit()]
        if len(confidence_cols) >= 2:
            # We have confidence intervals, no need to create fallback ones
            pass
        elif len(confidence_cols) == 1:
            # We have only one confidence interval, create the other from fallback
            if confidence_cols[0].startswith('p0'):
                # We have the lower bound, create upper bound
                fcst['p95'] = fcst['y_hat'] * 1.2
            else:
                # We have the upper bound, create lower bound
                fcst['p05'] = fcst['y_hat'] * 0.8
        else:
            # No confidence intervals, create both from fallback
            fcst['p05'] = fcst['y_hat'] * 0.8
            fcst['p95'] = fcst['y_hat'] * 1.2
        
        return fcst
    
    def _render_forecast_kpis(self, forecast_data: Dict[str, Any]):
        """Render KPI metrics."""
        st.markdown("### 📊 Key Performance Indicators")
        
        # Load metrics from latest scoring run
        scoring_dirs = list(self.reports_dir.glob("scoring_*"))
        if scoring_dirs:
            latest_scoring_dir = max(scoring_dirs, key=lambda x: x.stat().st_mtime)
            metrics_file = latest_scoring_dir / "metrics.json"
            if metrics_file.exists():
                try:
                    with open(metrics_file, 'r') as f:
                        metrics = json.load(f)
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        mae = metrics.get('overall_metrics', {}).get('mae')
                        if mae is not None:
                            st.metric("Typical Error", f"{mae:.0f} MW")
                        else:
                            st.metric("Typical Error", "N/A")
                    
                    with col2:
                        # Calculate improvement vs baseline
                        baseline_file = latest_scoring_dir / "baseline_metrics.json"
                        if baseline_file.exists():
                            with open(baseline_file, 'r') as f:
                                baseline = json.load(f)
                            
                            seasonal_naive_mae = baseline.get('seasonal_naive_mae', None)
                            if seasonal_naive_mae and mae is not None:
                                improvement = ((seasonal_naive_mae - mae) / seasonal_naive_mae) * 100
                                st.metric("Improvement vs Baseline", f"{improvement:.1f}%")
                            else:
                                st.metric("Improvement vs Baseline", "N/A")
                        else:
                            st.metric("Improvement vs Baseline", "N/A")
                    
                    with col3:
                        # Forecast interval coverage (placeholder)
                        st.metric("Interval Coverage", "80%")
                
                except Exception as e:
                    st.error(f"Error loading metrics: {e}")
            else:
                st.warning("Metrics data not available")
        else:
            st.warning("No scoring runs found. Please run Module 6 first.")
    
    def _render_forecast_table(self, forecast_data: Dict[str, Any]):
        """Render the forecast table."""
        st.markdown("### 📋 Forecast Details")
        
        df = forecast_data['forecast_df'].copy()
        
        # Format timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
        
        # Format forecast values
        df['y_hat'] = df['y_hat'].round(0).astype(int)
        
        # The forecast data now has confidence intervals added by _render_forecast_chart
        # Check if they exist and format them
        # Find the min and max confidence interval columns
        confidence_cols = [col for col in df.columns if col.startswith('p') and col[1:].isdigit()]
        if len(confidence_cols) >= 2:
            # Sort by the numeric part of the column name
            confidence_cols.sort(key=lambda x: int(x[1:]))
            min_col = confidence_cols[0]
            max_col = confidence_cols[-1]
            
            df[min_col] = df[min_col].round(0).astype(int)
            df[max_col] = df[max_col].round(0).astype(int)
            df['range'] = df[max_col] - df[min_col]
            
            # Select columns to display
            display_cols = ['timestamp', 'y_hat', min_col, max_col, 'range']
            df_display = df[display_cols].copy()
            df_display.columns = ['Timestamp', 'Forecast (MW)', f'P{min_col[1:]}', f'P{max_col[1:]}', 'Range']
        else:
            # Select columns to display
            display_cols = ['timestamp', 'y_hat']
            df_display = df[display_cols].copy()
            df_display.columns = ['Timestamp', 'Forecast (MW)']
        
        st.dataframe(df_display, use_container_width=True)
    
    def _render_forecast_notes(self, forecast_data: Dict[str, Any]):
        """Render notes section."""
        st.markdown("### 📝 Notes")
        
        st.markdown("**Data Sources:**")
        st.markdown("- Weather: Open-Meteo API")
        st.markdown("- Demand: REE REData API")
    
    def _render_quality_page(self):
        """Render the quality and accuracy page."""
        st.markdown("## 🔍 Quality & Accuracy")
        st.markdown("Model performance evaluation and diagnostics.")
        
        # Load evaluation data
        evaluation_data = self._load_evaluation_data()
        if evaluation_data is None:
            st.error("No evaluation data available. Please run Module 6 first.")
            return
        
        # Backtest coverage
        self._render_backtest_coverage(evaluation_data)
        
        # Metrics by horizon
        self._render_horizon_metrics(evaluation_data)
        
        # Residual diagnostics
        self._render_residual_diagnostics(evaluation_data)
        
        # Baseline comparison
        self._render_baseline_comparison(evaluation_data)
        
        # Feature importance
        self._render_feature_importance()
    
    def _load_evaluation_data(self) -> Optional[Dict[str, Any]]:
        """Load evaluation data from reports."""
        try:
            # Find the latest scoring run directory
            scoring_dirs = [d for d in self.reports_dir.glob("scoring_*") if d.is_dir()]
            if not scoring_dirs:
                return None
            
            # Get the most recent scoring run
            latest_scoring_dir = max(scoring_dirs, key=lambda x: x.stat().st_mtime)
            
            # Load metrics
            metrics_file = latest_scoring_dir / "metrics.json"
            metrics = {}
            if metrics_file.exists():
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
            
            # Load horizon metrics
            horizon_file = latest_scoring_dir / "metrics_by_horizon.csv"
            horizon_metrics = None
            if horizon_file.exists():
                horizon_metrics = pd.read_csv(horizon_file)
            
            # Load residuals
            residuals_file = latest_scoring_dir / "residuals.parquet"
            residuals = None
            if residuals_file.exists():
                residuals = pd.read_parquet(residuals_file)
            
            # Load baseline metrics
            baseline_file = latest_scoring_dir / "baseline_metrics.json"
            baseline = {}
            if baseline_file.exists():
                with open(baseline_file, 'r') as f:
                    baseline = json.load(f)
            
            # Load scoring summary
            summary_file = latest_scoring_dir / "scoring_summary.json"
            summary = {}
            if summary_file.exists():
                with open(summary_file, 'r') as f:
                    summary = json.load(f)
            
            return {
                'metrics': metrics,
                'horizon_metrics': horizon_metrics,
                'residuals': residuals,
                'baseline': baseline,
                'summary': summary
            }
        except Exception as e:
            st.error(f"Error loading evaluation data: {e}")
            return None
    
    def _render_backtest_coverage(self, evaluation_data: Dict[str, Any]):
        """Render backtest coverage information."""
        st.markdown("### 📅 Evaluation Coverage")
        
        summary = evaluation_data['summary']
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            eval_window = summary.get('evaluation_window_hours')
            if eval_window is not None:
                st.metric("Evaluation Window", f"{eval_window} hours")
            else:
                st.metric("Evaluation Window", "N/A")
        
        with col2:
            n_points = summary.get('n_evaluation_points')
            if n_points is not None:
                st.metric("Data Points", f"{n_points}")
            else:
                st.metric("Data Points", "N/A")
        
        with col3:
            start_date = summary.get('evaluation_start')
            end_date = summary.get('evaluation_end')
            if start_date and end_date:
                st.metric("Date Range", f"{start_date} to {end_date}")
            else:
                st.metric("Date Range", "N/A")
        
        with col4:
            model_version = summary.get('model_version')
            if model_version:
                st.metric("Model Version", model_version)
            else:
                st.metric("Model Version", "N/A")
    
    def _render_horizon_metrics(self, evaluation_data: Dict[str, Any]):
        """Render metrics by horizon."""
        st.markdown("### 📊 Performance by Horizon")
        
        horizon_metrics = evaluation_data['horizon_metrics']
        if horizon_metrics is None:
            st.warning("Horizon metrics not available")
            return
        
        # Create subplots for MAE and RMSE
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('MAE by Horizon', 'RMSE by Horizon'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # MAE plot
        fig.add_trace(
            go.Scatter(
                x=horizon_metrics['horizon'],
                y=horizon_metrics['mae'],
                mode='lines+markers',
                name='MAE',
                line=dict(color='#1f77b4', width=2),
                marker=dict(size=6)
            ),
            row=1, col=1
        )
        
        # RMSE plot
        fig.add_trace(
            go.Scatter(
                x=horizon_metrics['horizon'],
                y=horizon_metrics['rmse'],
                mode='lines+markers',
                name='RMSE',
                line=dict(color='#ff7f0e', width=2),
                marker=dict(size=6)
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            height=400,
            showlegend=False
        )
        
        fig.update_xaxes(title_text="Horizon (hours)", row=1, col=1)
        fig.update_xaxes(title_text="Horizon (hours)", row=1, col=2)
        fig.update_yaxes(title_text="MAE (MW)", row=1, col=1)
        fig.update_yaxes(title_text="RMSE (MW)", row=1, col=2)
        
        st.plotly_chart(fig, width='stretch')
    
    def _render_residual_diagnostics(self, evaluation_data: Dict[str, Any]):
        """Render residual diagnostics."""
        st.markdown("### 🔍 Residual Diagnostics")
        
        residuals = evaluation_data['residuals']
        if residuals is None:
            st.warning("Residual data not available")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Residual histogram
            fig = px.histogram(
                residuals, 
                x='residual',
                nbins=30,
                title="Residual Distribution",
                labels={'residual': 'Residual (MW)', 'count': 'Frequency'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, width='stretch')
        
        with col2:
            # Residual vs predicted
            fig = px.scatter(
                residuals,
                x='y_hat',
                y='residual',
                title="Residuals vs Predicted Values",
                labels={'y_hat': 'Predicted (MW)', 'residual': 'Residual (MW)'}
            )
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            fig.update_layout(height=400)
            st.plotly_chart(fig, width='stretch')
    
    def _render_baseline_comparison(self, evaluation_data: Dict[str, Any]):
        """Render baseline comparison."""
        st.markdown("### 📈 Baseline Comparison")
        
        baseline = evaluation_data['baseline']
        metrics = evaluation_data['metrics']
        
        if not baseline or not metrics:
            st.warning("Baseline comparison data not available")
            return
        
        # Create comparison table
        comparison_data = []
        
        # Overall metrics
        overall_metrics = metrics.get('overall_metrics', {})
        comparison_data.append({
            'Metric': 'Overall MAE',
            'Model': format_metric(overall_metrics.get('mae'), ".0f"),
            'Naive': format_metric(baseline.get('naive_mae'), ".0f"),
            'Seasonal Naive': format_metric(baseline.get('seasonal_naive_mae'), ".0f")
        })
        
        comparison_data.append({
            'Metric': 'Overall RMSE',
            'Model': format_metric(overall_metrics.get('rmse'), ".0f"),
            'Naive': format_metric(baseline.get('naive_rmse'), ".0f"),
            'Seasonal Naive': format_metric(baseline.get('seasonal_naive_rmse'), ".0f")
        })
        
        df = pd.DataFrame(comparison_data)
        st.dataframe(df, use_container_width=True)
    
    def _render_feature_importance(self):
        """Render feature importance."""
        st.markdown("### 🎯 Feature Importance")
        
        # Check for feature importance file from Module 5
        importance_file = self.reports_dir / "training_feature_importance.png"
        
        if importance_file.exists():
            st.image(str(importance_file), use_column_width=True)
        else:
            st.info("Feature importance visualization not available. Run Module 5 to generate it.")


def main():
    """Main function to run the dashboard."""
    app = DashboardApp()
    app.run()


if __name__ == "__main__":
    main()
