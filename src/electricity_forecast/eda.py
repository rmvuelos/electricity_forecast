"""
Module 2 - EDA (Exploratory Data Analysis)

Performs exploratory data analysis on ingested datasets and generates concise one-pager HTML reports.
The module is schema-agnostic and can analyze any dataset without prior knowledge of the structure.
"""

import logging
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import warnings

from .config import config

# Suppress matplotlib warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

# Set seaborn style for consistent plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


def setup_logging() -> logging.Logger:
    """Set up logging for the EDA module."""
    # Create logs directory if it doesn't exist
    Path(config.logs_dir).mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger('eda')
    logger.setLevel(getattr(logging, config.log_level))
    
    # Create file handler
    log_file = Path(config.logs_dir) / f"eda_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(getattr(logging, config.log_level))
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, config.log_level))
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def load_datasets(data_dir: str) -> Dict[str, pd.DataFrame]:
    """
    Load all Parquet datasets from the data directory.
    
    Args:
        data_dir: Directory containing Parquet files
    
    Returns:
        Dictionary mapping dataset names to DataFrames
    """
    data_path = Path(data_dir)
    datasets = {}
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    # Find all Parquet files
    parquet_files = list(data_path.glob("*.parquet"))
    
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found in {data_dir}")
    
    for file_path in parquet_files:
        dataset_name = file_path.stem  # Remove .parquet extension
        try:
            df = pd.read_parquet(file_path)
            datasets[dataset_name] = df
        except Exception as e:
            logging.warning(f"Failed to load {file_path}: {e}")
    
    return datasets


def analyze_dataset(df: pd.DataFrame, dataset_name: str) -> Dict[str, Any]:
    """
    Perform comprehensive analysis on a single dataset.
    
    Args:
        df: DataFrame to analyze
        dataset_name: Name of the dataset
    
    Returns:
        Dictionary containing analysis results
    """
    analysis = {
        'dataset_name': dataset_name,
        'dimensions': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object', 'category']).columns.tolist(),
        'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist(),
    }
    
    # Time series analysis if timestamp column exists
    timestamp_cols = [col for col in df.columns if 'time' in col.lower() or 'date' in col.lower()]
    if timestamp_cols:
        timestamp_col = timestamp_cols[0]  # Use first timestamp column
        analysis['timestamp_column'] = timestamp_col
        analysis['time_coverage'] = {
            'start': df[timestamp_col].min(),
            'end': df[timestamp_col].max(),
            'duration': df[timestamp_col].max() - df[timestamp_col].min()
        }
        
        # Determine granularity
        if len(df) > 1:
            time_diff = df[timestamp_col].diff().dropna()
            most_common_diff = time_diff.mode().iloc[0] if not time_diff.empty else None
            analysis['granularity'] = str(most_common_diff) if most_common_diff else 'variable'
        else:
            analysis['granularity'] = 'single_point'
    
    # Descriptive statistics for numeric columns
    if analysis['numeric_columns']:
        analysis['descriptive_stats'] = df[analysis['numeric_columns']].describe().to_dict()
    
    # Memory usage
    analysis['memory_usage'] = df.memory_usage(deep=True).sum()
    
    return analysis


def create_plots(df: pd.DataFrame, dataset_name: str, analysis: Dict[str, Any]) -> List[str]:
    """
    Create plots for the dataset and save them as images.
    
    Args:
        df: DataFrame to plot
        dataset_name: Name of the dataset
        analysis: Analysis results
    
    Returns:
        List of plot file paths
    """
    plot_files = []
    plots_dir = Path(config.reports_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Time series plot if timestamp column exists
    if 'timestamp_column' in analysis:
        timestamp_col = analysis['timestamp_column']
        numeric_cols = analysis['numeric_columns']
        
        if numeric_cols:
            # Create time series plot for first numeric column
            plt.figure(figsize=(12, 6))
            plt.plot(df[timestamp_col], df[numeric_cols[0]], alpha=0.7)
            plt.title(f'{dataset_name} - {numeric_cols[0]} Time Series')
            plt.xlabel('Time')
            plt.ylabel(numeric_cols[0])
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            plot_file = plots_dir / f"{dataset_name}_timeseries.png"
            plt.savefig(plot_file, dpi=150, bbox_inches='tight')
            plt.close()
            plot_files.append(str(plot_file))
    
    # Histograms for numeric columns
    numeric_cols = analysis['numeric_columns']
    if numeric_cols:
        n_cols = min(3, len(numeric_cols))  # Max 3 columns per row
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for i, col in enumerate(numeric_cols):
            if i < len(axes):
                axes[i].hist(df[col].dropna(), bins=30, alpha=0.7, edgecolor='black')
                axes[i].set_title(f'{col} Distribution')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Frequency')
        
        # Hide empty subplots
        for i in range(len(numeric_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plot_file = plots_dir / f"{dataset_name}_histograms.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        plot_files.append(str(plot_file))
    
    # Correlation heatmap for numeric columns
    if len(numeric_cols) > 1:
        plt.figure(figsize=(10, 8))
        correlation_matrix = df[numeric_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title(f'{dataset_name} - Correlation Matrix')
        plt.tight_layout()
        
        plot_file = plots_dir / f"{dataset_name}_correlation.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        plot_files.append(str(plot_file))
    
    return plot_files


def generate_html_report(analysis: Dict[str, Any], plot_files: List[str]) -> str:
    """
    Generate HTML report for a dataset.
    
    Args:
        analysis: Analysis results
        plot_files: List of plot file paths
    
    Returns:
        HTML content as string
    """
    dataset_name = analysis['dataset_name']
    rows, cols = analysis['dimensions']
    
    # Convert plot paths to relative paths for HTML
    relative_plot_files = []
    for plot_file in plot_files:
        plot_path = Path(plot_file)
        relative_path = plot_path.relative_to(Path(config.reports_dir))
        relative_plot_files.append(str(relative_path))
    
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>EDA Report - {dataset_name}</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
            .container {{ max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
            h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
            h2 {{ color: #34495e; margin-top: 30px; }}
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
            .missing {{ color: #e74c3c; }}
            .good {{ color: #27ae60; }}
            .warning {{ color: #f39c12; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📊 EDA Report: {dataset_name}</h1>
            
            <div class="summary">
                <h2>📋 Dataset Overview</h2>
                <div class="stats-grid">
                    <div class="stat-card">
                        <h3>Dimensions</h3>
                        <p><strong>{rows:,}</strong> rows × <strong>{cols}</strong> columns</p>
                    </div>
                    <div class="stat-card">
                        <h3>Memory Usage</h3>
                        <p><strong>{analysis['memory_usage'] / 1024:.1f}</strong> KB</p>
                    </div>
                    <div class="stat-card">
                        <h3>Missing Values</h3>
                        <p><strong>{sum(analysis['missing_values'].values())}</strong> total</p>
                    </div>
                </div>
            </div>
            
            <h2>📝 Column Information</h2>
            <table>
                <tr>
                    <th>Column</th>
                    <th>Type</th>
                    <th>Missing Values</th>
                    <th>Missing %</th>
                </tr>
    """
    
    # Add column information
    for col in analysis['columns']:
        missing_count = analysis['missing_values'][col]
        missing_pct = analysis['missing_percentage'][col]
        missing_class = 'missing' if missing_pct > 5 else 'good' if missing_pct == 0 else 'warning'
        
        html_content += f"""
                <tr>
                    <td><strong>{col}</strong></td>
                    <td>{analysis['dtypes'][col]}</td>
                    <td>{missing_count:,}</td>
                    <td class="{missing_class}">{missing_pct:.1f}%</td>
                </tr>
        """
    
    html_content += """
            </table>
    """
    
    # Add time series information if available
    if 'timestamp_column' in analysis:
        html_content += f"""
            <h2>⏰ Time Series Information</h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <h3>Time Column</h3>
                    <p><strong>{analysis['timestamp_column']}</strong></p>
                </div>
                <div class="stat-card">
                    <h3>Time Coverage</h3>
                    <p><strong>{analysis['time_coverage']['start']}</strong> to <strong>{analysis['time_coverage']['end']}</strong></p>
                </div>
                <div class="stat-card">
                    <h3>Duration</h3>
                    <p><strong>{analysis['time_coverage']['duration']}</strong></p>
                </div>
                <div class="stat-card">
                    <h3>Granularity</h3>
                    <p><strong>{analysis['granularity']}</strong></p>
                </div>
            </div>
        """
    
    # Add descriptive statistics if available
    if 'descriptive_stats' in analysis:
        html_content += """
            <h2>📈 Descriptive Statistics</h2>
            <table>
                <tr>
                    <th>Column</th>
                    <th>Count</th>
                    <th>Mean</th>
                    <th>Std</th>
                    <th>Min</th>
                    <th>25%</th>
                    <th>50%</th>
                    <th>75%</th>
                    <th>Max</th>
                </tr>
        """
        
        for col in analysis['numeric_columns']:
            stats = analysis['descriptive_stats'][col]
            html_content += f"""
                <tr>
                    <td><strong>{col}</strong></td>
                    <td>{stats['count']:,.0f}</td>
                    <td>{stats['mean']:.2f}</td>
                    <td>{stats['std']:.2f}</td>
                    <td>{stats['min']:.2f}</td>
                    <td>{stats['25%']:.2f}</td>
                    <td>{stats['50%']:.2f}</td>
                    <td>{stats['75%']:.2f}</td>
                    <td>{stats['max']:.2f}</td>
                </tr>
            """
        
        html_content += """
            </table>
        """
    
    # Add plots
    if relative_plot_files:
        html_content += """
            <h2>📊 Visualizations</h2>
        """
        
        for plot_file in relative_plot_files:
            plot_name = Path(plot_file).stem.replace(f"{dataset_name}_", "").replace("_", " ").title()
            html_content += f"""
            <div class="plot">
                <h3>{plot_name}</h3>
                <img src="{plot_file}" alt="{plot_name}">
            </div>
            """
    
    html_content += """
        </div>
    </body>
    </html>
    """
    
    return html_content


def save_html_report(html_content: str, dataset_name: str) -> str:
    """
    Save HTML report to file.
    
    Args:
        html_content: HTML content
        dataset_name: Name of the dataset
    
    Returns:
        Path to saved HTML file
    """
    # Create reports directory if it doesn't exist
    reports_path = Path(config.reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    # Save HTML file
    html_file = reports_path / f"{dataset_name}_eda_report.html"
    with open(html_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return str(html_file)


def print_summary(analyses: Dict[str, Dict[str, Any]], report_files: Dict[str, str]) -> None:
    """
    Print summary information to terminal.
    
    Args:
        analyses: Dictionary of analysis results
        report_files: Dictionary mapping dataset names to report file paths
    """
    print("\n" + "="*60)
    print("EDA SUMMARY")
    print("="*60)
    print(f"Datasets analyzed: {len(analyses)}")
    print()
    
    for dataset_name, analysis in analyses.items():
        rows, cols = analysis['dimensions']
        missing_total = sum(analysis['missing_values'].values())
        missing_pct = (missing_total / (rows * cols)) * 100
        
        print(f"📊 {dataset_name.upper()}:")
        print(f"  - Dimensions: {rows:,} rows × {cols} columns")
        print(f"  - Memory: {analysis['memory_usage'] / 1024:.1f} KB")
        print(f"  - Missing values: {missing_total:,} ({missing_pct:.1f}%)")
        
        if 'timestamp_column' in analysis:
            print(f"  - Time coverage: {analysis['time_coverage']['start']} to {analysis['time_coverage']['end']}")
            print(f"  - Granularity: {analysis['granularity']}")
        
        print(f"  - Report: {report_files[dataset_name]}")
        print()


def main():
    """Main function for EDA module."""
    # Setup logging
    logger = setup_logging()
    logger.info("Starting EDA module")
    
    try:
        # Load datasets
        logger.info(f"Loading datasets from {config.data_dir}")
        datasets = load_datasets(config.data_dir)
        logger.info(f"Loaded {len(datasets)} datasets: {list(datasets.keys())}")
        
        # Analyze each dataset
        analyses = {}
        report_files = {}
        
        for dataset_name, df in datasets.items():
            logger.info(f"Analyzing dataset: {dataset_name}")
            
            # Perform analysis
            analysis = analyze_dataset(df, dataset_name)
            analyses[dataset_name] = analysis
            
            # Create plots
            plot_files = create_plots(df, dataset_name, analysis)
            logger.info(f"Created {len(plot_files)} plots for {dataset_name}")
            
            # Generate HTML report
            html_content = generate_html_report(analysis, plot_files)
            report_file = save_html_report(html_content, dataset_name)
            report_files[dataset_name] = report_file
            
            logger.info(f"Generated report for {dataset_name}: {report_file}")
        
        # Print summary
        print_summary(analyses, report_files)
        
        logger.info("EDA completed successfully")
        
    except Exception as e:
        logger.error(f"EDA failed: {e}")
        raise


if __name__ == "__main__":
    main()
