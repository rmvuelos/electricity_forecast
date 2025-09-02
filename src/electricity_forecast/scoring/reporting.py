"""
Scoring Reporting

Functions for generating HTML reports and visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any
from datetime import datetime
from pathlib import Path
import logging

from .artifacts import ForecastResults, EvaluationResults
from .utils import format_metric, safe_float_format


def create_forecast_plots(forecast_results: ForecastResults,
                         evaluation_results: EvaluationResults,
                         output_dir: Path,
                         logger: logging.Logger) -> str:
    """
    Create plots for the HTML report.
    
    Args:
        forecast_results: Forecast results
        evaluation_results: Evaluation results
        output_dir: Directory to save plots
        logger: Logger for status updates
        
    Returns:
        Path to the saved plot file
    """
    logger.info("Creating forecast plots...")
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Scoring & Evaluation Results', fontsize=16, fontweight='bold')
    
    # Plot 1: Forecast vs Actual (evaluation period)
    ax1 = axes[0, 0]
    residuals_df = evaluation_results.residuals_df
    
    # Group by timestamp and calculate mean predictions
    eval_forecast = residuals_df.groupby('timestamp').agg({
        'y_true': 'mean',
        'y_hat': 'mean'
    }).reset_index()
    
    ax1.plot(eval_forecast['timestamp'], eval_forecast['y_true'], 
            label='Actual', linewidth=2, alpha=0.8)
    ax1.plot(eval_forecast['timestamp'], eval_forecast['y_hat'], 
            label='Predicted', linewidth=2, alpha=0.8)
    ax1.set_title('Forecast vs Actual (Evaluation Period)')
    ax1.set_xlabel('Timestamp')
    ax1.set_ylabel('Demand (MW)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Error by Horizon
    ax2 = axes[0, 1]
    horizon_metrics = evaluation_results.horizon_metrics
    horizons = list(horizon_metrics.keys())
    mae_values = [horizon_metrics[h]['mae'] for h in horizons]
    
    ax2.bar(horizons, mae_values, alpha=0.7, color='skyblue')
    ax2.set_title('MAE by Horizon')
    ax2.set_xlabel('Horizon (hours)')
    ax2.set_ylabel('MAE (MW)')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Residuals Distribution
    ax3 = axes[1, 0]
    residuals = evaluation_results.residuals_df['residual']
    ax3.hist(residuals, bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
    ax3.set_title('Residuals Distribution')
    ax3.set_xlabel('Residual (MW)')
    ax3.set_ylabel('Frequency')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Residuals vs Predicted
    ax4 = axes[1, 1]
    ax4.scatter(evaluation_results.residuals_df['y_hat'], 
               evaluation_results.residuals_df['residual'], 
               alpha=0.6, s=20)
    ax4.axhline(y=0, color='red', linestyle='--', alpha=0.8)
    ax4.set_title('Residuals vs Predicted')
    ax4.set_xlabel('Predicted Demand (MW)')
    ax4.set_ylabel('Residual (MW)')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = output_dir / "scoring_plots.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved plots to: {plot_path}")
    return str(plot_path)


def generate_html_report(forecast_results: ForecastResults,
                        evaluation_results: EvaluationResults,
                        model_metadata: Dict[str, Any],
                        output_dir: Path,
                        logger: logging.Logger) -> str:
    """
    Generate HTML report with visualizations.
    
    Args:
        forecast_results: Forecast results
        evaluation_results: Evaluation results
        model_metadata: Model metadata
        output_dir: Directory to save report
        logger: Logger for status updates
        
    Returns:
        Path to the generated HTML report
    """
    logger.info("Generating HTML report...")
    
    # Create plots first
    plot_path = create_forecast_plots(forecast_results, evaluation_results, output_dir, logger)
    
    # Generate HTML content
    html_content = _create_html_content(forecast_results, evaluation_results, model_metadata)
    
    # Save HTML report
    report_path = output_dir / "scoring_evaluation.html"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    logger.info(f"HTML report saved to: {report_path}")
    return str(report_path)


def _create_html_content(forecast_results: ForecastResults,
                        evaluation_results: EvaluationResults,
                        model_metadata: Dict[str, Any]) -> str:
    """
    Create HTML content for the report.
    
    Args:
        forecast_results: Forecast results
        evaluation_results: Evaluation results
        model_metadata: Model metadata
        
    Returns:
        HTML content as string
    """
    overall_metrics = evaluation_results.overall_metrics
    baseline_metrics = evaluation_results.baseline_metrics
    
    # Calculate improvements
    improvement_vs_naive = None
    improvement_vs_seasonal = None
    
    if 'mae' in overall_metrics:
        model_mae = overall_metrics['mae']
        naive_mae = baseline_metrics['naive_mae']
        seasonal_naive_mae = baseline_metrics['seasonal_naive_mae']
        
        if not np.isnan(naive_mae):
            improvement_vs_naive = (naive_mae - model_mae) / naive_mae * 100
        if not np.isnan(seasonal_naive_mae):
            improvement_vs_seasonal = (seasonal_naive_mae - model_mae) / seasonal_naive_mae * 100
    
    # Format metric values using safe formatters
    mae_value = format_metric(overall_metrics.get('mae'), ".0f")
    rmse_value = format_metric(overall_metrics.get('rmse'), ".0f")
    naive_mae_value = format_metric(baseline_metrics.get('naive_mae'), ".0f")
    seasonal_naive_mae_value = format_metric(baseline_metrics.get('seasonal_naive_mae'), ".0f")
    improvement_naive = safe_float_format(improvement_vs_naive, ".1f")
    improvement_seasonal = safe_float_format(improvement_vs_seasonal, ".1f")
    
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Scoring & Evaluation Report - {datetime.now().strftime('%Y-%m-%d %H:%M')}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
        .metric-card {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 15px; border-radius: 8px; text-align: center; }}
        .metric-value {{ font-size: 24px; font-weight: bold; margin: 5px 0; }}
        .metric-label {{ font-size: 14px; opacity: 0.9; }}
        .table-container {{ overflow-x: auto; margin: 20px 0; }}
        table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .plot-container {{ text-align: center; margin: 20px 0; }}
        .plot-container img {{ max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
        .info-section {{ background: #d1ecf1; border: 1px solid #bee5eb; padding: 15px; border-radius: 5px; margin: 20px 0; }}
        .info-section h3 {{ color: #0c5460; margin-top: 0; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Scoring & Evaluation Report</h1>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p><strong>Model Version:</strong> {model_metadata.get('training_date', 'Unknown')}</p>
        
        <div class="info-section">
            <h3>📋 Run Information</h3>
            <p><strong>Forecast Period:</strong> {forecast_results.forecast_start.strftime('%Y-%m-%d %H:%M')} to {forecast_results.forecast_end.strftime('%Y-%m-%d %H:%M')}</p>
            <p><strong>Evaluation Period:</strong> {evaluation_results.evaluation_start.strftime('%Y-%m-%d %H:%M')} to {evaluation_results.evaluation_end.strftime('%Y-%m-%d %H:%M')}</p>
            <p><strong>Last Data Update:</strong> {forecast_results.latest_demand.strftime('%Y-%m-%d %H:%M')}</p>
        </div>
        
        <h2>🎯 Model Performance</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-value">{mae_value}</div>
                <div class="metric-label">MAE (MW)</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{rmse_value}</div>
                <div class="metric-label">RMSE (MW)</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{improvement_naive}</div>
                <div class="metric-label">vs Naive Baseline</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{improvement_seasonal}</div>
                <div class="metric-label">vs Seasonal Naive</div>
            </div>
        </div>
        
        <h2>📈 Visualizations</h2>
        <div class="plot-container">
            <img src="scoring_plots.png" alt="Scoring Plots">
        </div>
        
        <h2>📊 Baseline Comparison</h2>
        <div class="table-container">
            <table>
                <tr><th>Metric</th><th>Model</th><th>Naive Baseline</th><th>Seasonal Naive</th></tr>
                <tr><td>MAE (MW)</td><td>{mae_value}</td><td>{naive_mae_value}</td><td>{seasonal_naive_mae_value}</td></tr>
            </table>
        </div>
        
        <h2>⏰ Performance by Horizon</h2>
        <div class="table-container">
            <table>
                <tr><th>Horizon (h)</th><th>MAE (MW)</th><th>RMSE (MW)</th></tr>
"""
    
    # Add horizon metrics
    for horizon in sorted(evaluation_results.horizon_metrics.keys()):
        metrics = evaluation_results.horizon_metrics[horizon]
        horizon_mae = format_metric(metrics.get('mae'), ".0f")
        horizon_rmse = format_metric(metrics.get('rmse'), ".0f")
        html_content += f"""
                <tr><td>{horizon}</td><td>{horizon_mae}</td><td>{horizon_rmse}</td></tr>
"""
    
    html_content += """
            </table>
        </div>
    </div>
</body>
</html>
"""
    
    return html_content


def print_summary(forecast_results: ForecastResults,
                 evaluation_results: EvaluationResults,
                 model_metadata: Dict[str, Any],
                 logger: logging.Logger) -> None:
    """
    Print summary to terminal using logger.
    
    Args:
        forecast_results: Forecast results
        evaluation_results: Evaluation results
        model_metadata: Model metadata
        logger: Logger for output
    """
    logger.info("=" * 60)
    logger.info("SCORING & EVALUATION SUMMARY")
    logger.info("=" * 60)
    
    logger.info(f"Model Version: {model_metadata.get('training_date', 'Unknown')}")
    logger.info(f"Data Freshness: {forecast_results.latest_demand.strftime('%Y-%m-%d %H:%M')}")
    
    logger.info(f"Forecast Window:")
    logger.info(f"  Start: {forecast_results.forecast_start.strftime('%Y-%m-%d %H:%M')}")
    logger.info(f"  End: {forecast_results.forecast_end.strftime('%Y-%m-%d %H:%M')}")
    logger.info(f"  Duration: {len(forecast_results.forecast_df)} hours")
    
    logger.info(f"Evaluation Window:")
    logger.info(f"  Start: {evaluation_results.evaluation_start.strftime('%Y-%m-%d %H:%M')}")
    logger.info(f"  End: {evaluation_results.evaluation_end.strftime('%Y-%m-%d %H:%M')}")
    logger.info(f"  Duration: {evaluation_results.evaluation_samples} samples")
    
    logger.info(f"Model Performance:")
    overall_metrics = evaluation_results.overall_metrics
    baseline_metrics = evaluation_results.baseline_metrics
    
    if 'mae' in overall_metrics:
        model_mae = overall_metrics['mae']
        logger.info(f"  MAE: {model_mae:.0f} MW")
        
        # Calculate improvements
        naive_mae = baseline_metrics['naive_mae']
        seasonal_naive_mae = baseline_metrics['seasonal_naive_mae']
        
        if not np.isnan(naive_mae):
            improvement_vs_naive = (naive_mae - model_mae) / naive_mae * 100
            logger.info(f"  vs Naive: {improvement_vs_naive:.1f}% improvement")
        
        if not np.isnan(seasonal_naive_mae):
            improvement_vs_seasonal = (seasonal_naive_mae - model_mae) / seasonal_naive_mae * 100
            logger.info(f"  vs Seasonal Naive: {improvement_vs_seasonal:.1f}% improvement")
    
    if 'rmse' in overall_metrics:
        logger.info(f"  RMSE: {overall_metrics['rmse']:.0f} MW")
    
    logger.info("=" * 60)
