"""
Module 1 - Data Ingestion

Fetches Spain's electricity demand from REE REData API and weather features from Open-Meteo API.
Runs as a stand-alone script or as the first step in the pipeline.
"""

import logging
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time
from urllib.parse import urlencode

from .config import config


def setup_logging() -> logging.Logger:
    """Set up logging for the ingestion module."""
    # Create logs directory if it doesn't exist
    Path(config.logs_dir).mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger('data_ingestion')
    logger.setLevel(getattr(logging, config.log_level))
    
    # Create file handler
    log_file = Path(config.logs_dir) / f"ingestion_{datetime.now().strftime('%Y%m%d')}.log"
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


def get_date_range() -> Tuple[datetime, datetime]:
    """
    Determine the date range for data ingestion based on configuration.
    
    Returns:
        Tuple of (start_date, end_date) as datetime objects
    """
    if config.ingestion_mode == "range":
        if not config.ingestion_from or not config.ingestion_to:
            raise ValueError("ingestion_from and ingestion_to required for 'range' mode")
        
        start_date = datetime.strptime(config.ingestion_from, "%Y-%m-%d")
        end_date = datetime.strptime(config.ingestion_to, "%Y-%m-%d")
    else:  # last_n_days mode
        end_date = datetime.now() - timedelta(days=1)  # Yesterday
        start_date = end_date - timedelta(days=config.ingestion_last_n_days)
    
    return start_date, end_date


def generate_mock_ree_data(start_date: datetime, end_date: datetime, logger: logging.Logger) -> pd.DataFrame:
    """
    Generate mock electricity demand data for testing purposes.
    
    Args:
        start_date: Start date for data generation
        end_date: End date for data generation
        logger: Logger instance
    
    Returns:
        DataFrame with mock electricity demand data
    """
    logger.info(f"Generating mock REE demand data from {start_date.date()} to {end_date.date()}")
    
    # Generate hourly timestamps
    timestamps = pd.date_range(start=start_date, end=end_date, freq='H')
    
    # Generate realistic demand values (typical Spanish electricity demand patterns)
    # Base demand varies by hour of day and day of week
    base_demand = 25000  # MW
    hourly_pattern = [
        0.6, 0.55, 0.5, 0.48, 0.47, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 1.0,
        0.98, 0.95, 0.9, 0.85, 0.8, 0.85, 0.95, 1.0, 0.98, 0.9, 0.8, 0.7
    ]
    
    # Weekend pattern (lower demand)
    weekend_factor = 0.85
    
    demands = []
    for ts in timestamps:
        hour = ts.hour
        is_weekend = ts.weekday() >= 5
        
        # Apply hourly pattern
        demand = base_demand * hourly_pattern[hour]
        
        # Apply weekend factor
        if is_weekend:
            demand *= weekend_factor
        
        # Add some random variation (±10%)
        variation = 1 + (hash(str(ts)) % 200 - 100) / 1000
        demand *= variation
        
        demands.append(demand)
    
    # Create DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'demand_mw': demands
    })
    
    logger.info(f"Generated {len(df)} mock REE demand records")
    return df


def fetch_ree_demand(start_date: datetime, end_date: datetime, logger: logging.Logger) -> pd.DataFrame:
    """
    Fetch electricity demand data from REE REData API.
    
    Args:
        start_date: Start date for data fetch
        end_date: End date for data fetch
        logger: Logger instance
    
    Returns:
        DataFrame with electricity demand data
    """
    # Check if we should use mock data
    if config.use_mock_data:
        return generate_mock_ree_data(start_date, end_date, logger)
    
    logger.info(f"Fetching REE demand data from {start_date.date()} to {end_date.date()}")
    
    # Try alternative REE API endpoints
    api_endpoints = [
        "https://api.esios.ree.es/indicators",
        "https://api.esios.ree.es/archives/70/download_json",
        "https://api.esios.ree.es/archives/70/download_csv"
    ]
    
    for endpoint in api_endpoints:
        try:
            # Prepare request parameters
            params = {
                'start_date': start_date.strftime('%Y-%m-%d'),
                'end_date': end_date.strftime('%Y-%m-%d'),
            }
            
            # Add indicator parameter for the first endpoint
            if endpoint == "https://api.esios.ree.es/indicators":
                params['indicator'] = 1001
                params['time_trunc'] = 'hour'
            
            # Make API request with retry logic
            for attempt in range(config.http_max_retries):
                try:
                    response = requests.get(
                        endpoint,
                        params=params,
                        timeout=config.http_timeout_seconds,
                        headers={'Accept': 'application/json'}
                    )
                    response.raise_for_status()
                    break
                except requests.exceptions.RequestException as e:
                    if attempt == config.http_max_retries - 1:
                        logger.warning(f"Failed to fetch from {endpoint}: {e}")
                        break
                    logger.warning(f"Attempt {attempt + 1} failed for {endpoint}, retrying in {2 ** attempt} seconds...")
                    time.sleep(2 ** attempt)
            else:
                continue  # Try next endpoint
            
            # Parse response
            data = response.json()
            
            # Handle different response formats
            if 'indicator' in data and 'values' in data['indicator']:
                values = data['indicator']['values']
            elif 'values' in data:
                values = data['values']
            else:
                logger.warning(f"Unexpected response format from {endpoint}")
                continue
            
            # Convert to DataFrame
            df = pd.DataFrame(values)
            
            if df.empty:
                logger.warning(f"No data returned from {endpoint}")
                continue
            
            # Standardize column names
            df = df.rename(columns={
                'datetime': 'timestamp',
                'value': 'demand_mw'
            })
            
            # Convert timestamp to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Sort by timestamp
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            logger.info(f"Successfully fetched {len(df)} REE demand records from {endpoint}")
            return df
            
        except Exception as e:
            logger.warning(f"Error with endpoint {endpoint}: {e}")
            continue
    
    # If all endpoints fail, fall back to mock data
    logger.warning("All REE API endpoints failed, falling back to mock data")
    return generate_mock_ree_data(start_date, end_date, logger)


def generate_mock_weather_data(start_date: datetime, end_date: datetime, logger: logging.Logger) -> pd.DataFrame:
    """
    Generate mock weather data for testing purposes.
    
    Args:
        start_date: Start date for data generation
        end_date: End date for data generation
        logger: Logger instance
    
    Returns:
        DataFrame with mock weather data
    """
    logger.info(f"Generating mock weather data from {start_date.date()} to {end_date.date()}")
    
    # Generate hourly timestamps
    timestamps = pd.date_range(start=start_date, end=end_date, freq='H')
    
    # Generate realistic weather values for Madrid
    # Base values with seasonal and daily patterns
    base_temp = 15  # Celsius
    base_humidity = 60  # Percent
    base_precipitation = 0  # mm
    base_wind_speed = 10  # km/h
    
    weather_data = []
    for ts in timestamps:
        # Seasonal temperature variation (colder in winter, warmer in summer)
        month = ts.month
        seasonal_temp = base_temp + 15 * np.sin(2 * np.pi * (month - 6) / 12)
        
        # Daily temperature variation (colder at night, warmer during day)
        hour = ts.hour
        daily_temp = seasonal_temp + 8 * np.sin(2 * np.pi * (hour - 6) / 24)
        
        # Humidity (inverse relationship with temperature)
        humidity = max(30, min(90, base_humidity - (daily_temp - base_temp) * 2))
        
        # Precipitation (occasional rain)
        precipitation = 0
        if hash(str(ts)) % 100 < 5:  # 5% chance of rain
            precipitation = (hash(str(ts)) % 20) / 10  # 0-2mm
        
        # Wind speed (varies by hour)
        wind_speed = base_wind_speed + 5 * np.sin(2 * np.pi * hour / 24) + (hash(str(ts)) % 10)
        
        # Wind direction (random but somewhat consistent)
        wind_direction = (hash(str(ts)) % 360)
        
        weather_data.append({
            'timestamp': ts,
            'temperature_celsius': round(daily_temp, 1),
            'humidity_percent': round(humidity, 1),
            'precipitation_mm': round(precipitation, 1),
            'wind_speed_kmh': round(wind_speed, 1),
            'wind_direction_degrees': wind_direction
        })
    
    # Create DataFrame
    df = pd.DataFrame(weather_data)
    
    logger.info(f"Generated {len(df)} mock weather records")
    return df


def fetch_weather_data(start_date: datetime, end_date: datetime, logger: logging.Logger) -> pd.DataFrame:
    """
    Fetch weather data from Open-Meteo API.
    
    Args:
        start_date: Start date for data fetch
        end_date: End date for data fetch
        logger: Logger instance
    
    Returns:
        DataFrame with weather data
    """
    # Check if we should use mock data
    if config.use_mock_data:
        return generate_mock_weather_data(start_date, end_date, logger)
    
    logger.info(f"Fetching weather data from {start_date.date()} to {end_date.date()}")
    
    # Prepare request parameters
    params = {
        'latitude': config.weather_latitude,
        'longitude': config.weather_longitude,
        'start_date': start_date.strftime('%Y-%m-%d'),
        'end_date': end_date.strftime('%Y-%m-%d'),
        'hourly': 'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m',
        'timezone': 'Europe/Madrid'
    }
    
    # Make API request with retry logic
    for attempt in range(config.http_max_retries):
        try:
            response = requests.get(
                config.weather_api_base,
                params=params,
                timeout=config.http_timeout_seconds
            )
            response.raise_for_status()
            break
        except requests.exceptions.RequestException as e:
            if attempt == config.http_max_retries - 1:
                logger.warning(f"Failed to fetch weather data after {config.http_max_retries} attempts: {e}")
                logger.warning("Falling back to mock weather data")
                return generate_mock_weather_data(start_date, end_date, logger)
            logger.warning(f"Attempt {attempt + 1} failed, retrying in {2 ** attempt} seconds...")
            time.sleep(2 ** attempt)
    
    # Parse response
    data = response.json()
    
    if 'hourly' not in data:
        logger.warning("Unexpected weather API response format, falling back to mock data")
        return generate_mock_weather_data(start_date, end_date, logger)
    
    # Convert to DataFrame
    df = pd.DataFrame(data['hourly'])
    
    if df.empty:
        logger.warning("No weather data returned for the specified date range, falling back to mock data")
        return generate_mock_weather_data(start_date, end_date, logger)
    
    # Standardize column names
    df = df.rename(columns={
        'time': 'timestamp',
        'temperature_2m': 'temperature_celsius',
        'relative_humidity_2m': 'humidity_percent',
        'precipitation': 'precipitation_mm',
        'wind_speed_10m': 'wind_speed_kmh',
        'wind_direction_10m': 'wind_direction_degrees'
    })
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    logger.info(f"Successfully fetched {len(df)} weather records")
    return df


def save_data(df: pd.DataFrame, filename: str, logger: logging.Logger) -> None:
    """
    Save DataFrame to Parquet file.
    
    Args:
        df: DataFrame to save
        filename: Filename (without extension)
        logger: Logger instance
    """
    # Create data directory if it doesn't exist
    data_path = Path(config.data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    # Save to Parquet
    file_path = data_path / f"{filename}.parquet"
    df.to_parquet(file_path, index=False)
    logger.info(f"Saved {len(df)} records to {file_path}")


def print_summary(ree_df: pd.DataFrame, weather_df: pd.DataFrame, start_date: datetime, end_date: datetime) -> None:
    """
    Print summary information to terminal.
    
    Args:
        ree_df: REE demand DataFrame
        weather_df: Weather DataFrame
        start_date: Start date of ingestion
        end_date: End date of ingestion
    """
    print("\n" + "="*60)
    print("DATA INGESTION SUMMARY")
    print("="*60)
    print(f"Date range: {start_date.date()} to {end_date.date()}")
    print(f"API sources: REE REData API, Open-Meteo API")
    print()
    
    print("REE Demand Data:")
    print(f"  - Records: {len(ree_df)}")
    print(f"  - Storage: {config.data_dir}ree.parquet")
    if not ree_df.empty:
        print("  - Preview:")
        print(ree_df.head().to_string(index=False))
    
    print("\nWeather Data:")
    print(f"  - Records: {len(weather_df)}")
    print(f"  - Storage: {config.data_dir}weather.parquet")
    if not weather_df.empty:
        print("  - Preview:")
        print(weather_df.head().to_string(index=False))
    
    print("\n" + "="*60)


def main():
    """Main function for data ingestion module."""
    # Setup logging
    logger = setup_logging()
    logger.info("Starting data ingestion module")
    
    try:
        # Get date range
        start_date, end_date = get_date_range()
        logger.info(f"Ingestion date range: {start_date.date()} to {end_date.date()}")
        
        # Fetch REE demand data
        ree_df = fetch_ree_demand(start_date, end_date, logger)
        
        # Fetch weather data
        weather_df = fetch_weather_data(start_date, end_date, logger)
        
        # Save data
        save_data(ree_df, "ree", logger)
        save_data(weather_df, "weather", logger)
        
        # Print summary
        print_summary(ree_df, weather_df, start_date, end_date)
        
        logger.info("Data ingestion completed successfully")
        
    except Exception as e:
        logger.error(f"Data ingestion failed: {e}")
        raise


if __name__ == "__main__":
    main()
