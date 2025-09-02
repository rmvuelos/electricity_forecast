"""
Main module for EDA2b - Deep Exploratory Analysis

Orchestrates all deep exploratory analyses and generates the comprehensive report.
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime
import warnings

from ..config import config
from .conditional_analysis import ConditionalAnalyzer
from .interaction_analysis import InteractionAnalyzer
from .extended_lag_analysis import ExtendedLagAnalyzer
from .nonlinear_analysis import NonlinearAnalyzer
from .advanced_seasonality import AdvancedSeasonalityAnalyzer
from .feature_validation import FeatureValidator
from .report_generator import ReportGenerator

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
warnings.filterwarnings('ignore', category=RuntimeWarning)


def setup_logging() -> logging.Logger:
    """Set up logging for the EDA2b module."""
    # Create logs directory if it doesn't exist
    Path(config.logs_dir).mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger('eda2b')
    logger.setLevel(getattr(logging, config.log_level))
    
    # Create file handler
    log_file = Path(config.logs_dir) / f"eda2b_{datetime.now().strftime('%Y%m%d')}.log"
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


def load_and_prepare_data(data_dir: str) -> pd.DataFrame:
    """
    Load and prepare the merged dataset for deep analysis.
    
    Args:
        data_dir: Directory containing Parquet files
    
    Returns:
        Prepared DataFrame with additional time-based features
    """
    data_path = Path(data_dir)
    
    # Load REE data
    ree_file = data_path / "ree.parquet"
    if not ree_file.exists():
        raise FileNotFoundError(f"REE data file not found: {ree_file}")
    
    ree_df = pd.read_parquet(ree_file)
    logging.info(f"Loaded REE data: {ree_df.shape}")
    
    # Load weather data
    weather_file = data_path / "weather.parquet"
    if not weather_file.exists():
        raise FileNotFoundError(f"Weather data file not found: {weather_file}")
    
    weather_df = pd.read_parquet(weather_file)
    logging.info(f"Loaded weather data: {weather_df.shape}")
    
    # Merge datasets on timestamp
    merged_df = pd.merge(ree_df, weather_df, on='timestamp', how='inner')
    logging.info(f"Merged dataset: {merged_df.shape}")
    
    # Sort by timestamp
    merged_df = merged_df.sort_values('timestamp').reset_index(drop=True)
    
    # Add time-based features for conditional analysis
    merged_df['hour'] = merged_df['timestamp'].dt.hour
    merged_df['day_of_week'] = merged_df['timestamp'].dt.dayofweek
    merged_df['day_of_week_name'] = merged_df['timestamp'].dt.day_name()
    merged_df['is_weekend'] = merged_df['day_of_week'].isin([5, 6])  # Saturday, Sunday
    merged_df['is_peak_hour'] = merged_df['hour'].isin([8, 9, 10, 11, 18, 19, 20, 21])
    merged_df['is_night'] = merged_df['hour'].isin([22, 23, 0, 1, 2, 3, 4, 5, 6])
    
    # Add interaction features
    merged_df['temp_humidity_interaction'] = merged_df['temperature_celsius'] * merged_df['humidity_percent']
    merged_df['temp_squared'] = merged_df['temperature_celsius'] ** 2
    
    return merged_df


def run_deep_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Run all deep exploratory analyses.
    
    Args:
        df: Prepared DataFrame with time-based features
    
    Returns:
        Dictionary containing all analysis results
    """
    results = {}
    
    # 1. Conditional Analysis
    logging.info("Running conditional analysis...")
    conditional_analyzer = ConditionalAnalyzer()
    results['conditional_analysis'] = conditional_analyzer.analyze(df)
    
    # 2. Interaction Analysis
    logging.info("Running interaction analysis...")
    interaction_analyzer = InteractionAnalyzer()
    results['interaction_analysis'] = interaction_analyzer.analyze(df)
    
    # 3. Extended Lag Analysis
    logging.info("Running extended lag analysis...")
    lag_analyzer = ExtendedLagAnalyzer()
    results['extended_lag_analysis'] = lag_analyzer.analyze(df)
    
    # 4. Non-linear Analysis
    logging.info("Running non-linear analysis...")
    nonlinear_analyzer = NonlinearAnalyzer()
    results['nonlinear_analysis'] = nonlinear_analyzer.analyze(df)
    
    # 5. Advanced Seasonality Analysis
    logging.info("Running advanced seasonality analysis...")
    seasonality_analyzer = AdvancedSeasonalityAnalyzer()
    results['advanced_seasonality'] = seasonality_analyzer.analyze(df)
    
    # 6. Feature Validation
    logging.info("Running feature validation...")
    feature_validator = FeatureValidator()
    results['feature_validation'] = feature_validator.analyze(df)
    
    return results


def print_summary(results: Dict[str, Any], report_file: str) -> None:
    """
    Print summary information to terminal.
    
    Args:
        results: Results from all analyses
        report_file: Path to the generated report
    """
    print("\n" + "="*60)
    print("EDA2b - DEEP EXPLORATORY ANALYSIS SUMMARY")
    print("="*60)
    
    # Conditional Analysis Summary
    if 'conditional_analysis' in results:
        cond_results = results['conditional_analysis']
        print(f"\n📊 Conditional Analysis:")
        if 'weekday_weekend_differences' in cond_results:
            diff = cond_results['weekday_weekend_differences']
            print(f"  - Weekday vs Weekend demand difference: {diff['demand_diff']:.1f} MW")
            print(f"  - Temperature effect difference: {diff['temp_effect_diff']:.3f}")
    
    # Interaction Analysis Summary
    if 'interaction_analysis' in results:
        int_results = results['interaction_analysis']
        print(f"\n🔄 Interaction Analysis:")
        if 'temp_humidity_interaction' in int_results:
            interaction = int_results['temp_humidity_interaction']
            print(f"  - Temperature-Humidity interaction strength: {interaction['correlation']:.3f}")
    
    # Extended Lag Analysis Summary
    if 'extended_lag_analysis' in results:
        lag_results = results['extended_lag_analysis']
        print(f"\n⏰ Extended Lag Analysis:")
        if 'optimal_lags' in lag_results:
            optimal = lag_results['optimal_lags']
            print(f"  - Optimal temperature lag: {optimal['temperature']} hours")
            print(f"  - Optimal humidity lag: {optimal['humidity']} hours")
    
    # Non-linear Analysis Summary
    if 'nonlinear_analysis' in results:
        nl_results = results['nonlinear_analysis']
        print(f"\n📈 Non-linear Analysis:")
        if 'temperature_curves' in nl_results:
            curves = nl_results['temperature_curves']
            print(f"  - Best fitting curve: {curves['best_fit']}")
            print(f"  - R² score: {curves['r2_score']:.3f}")
    
    # Feature Validation Summary
    if 'feature_validation' in results:
        feat_results = results['feature_validation']
        print(f"\n🎯 Feature Validation:")
        if 'enhanced_importance' in feat_results:
            importance = feat_results['enhanced_importance']
            print(f"  - Top enhanced feature: {importance['top_feature']}")
            print(f"  - Improvement over baseline: {importance['improvement']:.1%}")
    
    print(f"\n📄 Deep Analysis Report: {report_file}")
    print("\n" + "="*60)


def main():
    """Main function for EDA2b module."""
    # Setup logging
    logger = setup_logging()
    logger.info("Starting EDA2b - Deep Exploratory Analysis")
    
    try:
        # Load and prepare data
        logger.info(f"Loading and preparing data from {config.data_dir}")
        df = load_and_prepare_data(config.data_dir)
        logger.info(f"Prepared dataset shape: {df.shape}")
        
        # Run deep analysis
        logger.info("Running deep exploratory analyses...")
        results = run_deep_analysis(df)
        
        # Generate report
        logger.info("Generating deep analysis report...")
        report_generator = ReportGenerator()
        report_file = report_generator.generate_report(df, results)
        logger.info(f"Generated report: {report_file}")
        
        # Print summary
        print_summary(results, report_file)
        
        logger.info("EDA2b completed successfully")
        
    except Exception as e:
        logger.error(f"EDA2b failed: {e}")
        raise


if __name__ == "__main__":
    main()
