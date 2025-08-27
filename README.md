# Electricity Forecasting System for Spain

A short-term electricity consumption forecasting system that ingests data from REE REData API and weather APIs to predict 72 hours ahead at hourly resolution.

## Project Structure

```
elec_forecast_v4/
├── src/elec_forecast_v4/
│   ├── __init__.py
│   ├── config.py              # Centralized configuration
│   ├── data_ingestion.py      # Module 1: Data Ingestion
│   ├── eda.py                 # Module 2: EDA
│   └── eda2.py                # Module 3: EDA2
├── scripts/
│   ├── run_ingestion.py       # Standalone ingestion script
│   ├── run_eda.py             # Standalone EDA script
│   ├── run_eda2.py            # Standalone EDA2 script
│   ├── test_ingestion.py      # Test script for Module 1
│   ├── test_eda.py            # Test script for Module 2
│   └── test_eda2.py           # Test script for Module 3
├── data/
│   └── raw/                   # Raw data storage (created by ingestion)
├── reports/                   # EDA reports and plots (created by Module 2)
├── logs/                      # Log files (created by modules)
├── config.yaml               # Non-secret configuration
├── env.example               # Environment variables template
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## Installation

1. **Clone the repository** (if not already done)
2. **Activate the virtual environment**:
   ```bash
   # On Windows
   venv\Scripts\activate
   
   # On Unix/MacOS
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up configuration** (optional):
   ```bash
   # Copy the environment template
   cp env.example .env
   
   # Edit .env with your specific settings
   # (Most settings have sensible defaults)
   ```

## Module 1: Data Ingestion

The data ingestion module fetches:
- **Electricity demand data** from REE REData API (Spain's grid operator)
- **Weather data** from Open-Meteo API (Madrid location)

**Note**: The module includes fallback mock data generation for testing purposes when APIs are unavailable or for development.

## Module 2: EDA (Exploratory Data Analysis)

The EDA module performs comprehensive analysis on ingested datasets and generates:
- **Schema-agnostic analysis**: Works with any dataset structure
- **HTML reports**: One-pager reports for each dataset
- **Visualizations**: Time series plots, histograms, and correlation matrices
- **Statistical summaries**: Descriptive statistics and data quality metrics

### Running the Module

**Option 1: Standalone script**
```bash
python scripts/run_eda.py
```

**Option 2: As a module**
```bash
python -m src.elec_forecast_v4.eda
```

### Output

The module produces:

1. **Terminal summary** with:
   - List of datasets analyzed
   - Key statistics (row count, column count, time coverage)
   - Missing value percentages

2. **HTML reports** (one per dataset):
   - `reports/{dataset}_eda_report.html` - Comprehensive analysis report
   - `reports/plots/` - Visualization images (PNG format)

### Report Contents

Each HTML report includes:
- **Dataset overview**: Dimensions, memory usage, missing values
- **Column information**: Data types, missing value analysis
- **Time series analysis**: Coverage, granularity, duration
- **Descriptive statistics**: Min, max, mean, std, quartiles
- **Visualizations**: Time series plots, histograms, correlation matrices

## Module 3: EDA2 (Advanced Analysis)

The EDA2 module performs combined analysis of electricity demand and weather data, focusing on:
- **Cross-dataset relationships**: Correlations between demand and weather variables
- **Lag analysis**: Auto-correlations and cross-correlations with time delays
- **Seasonality patterns**: Daily and weekly patterns in both datasets
- **Feature importance**: Mutual information analysis for predictive features
- **Predictive insights**: Recommendations for feature engineering

### Running the Module

**Option 1: Standalone script**
```bash
python scripts/run_eda2.py
```

**Option 2: As a module**
```bash
python -m src.elec_forecast_v4.eda2
```

### Output

The module produces:

1. **Terminal summary** with:
   - Combined dataset dimensions and time coverage
   - Key correlations between demand and weather
   - Top predictive features by importance

2. **Integrated HTML report**:
   - `reports/eda2.html` - Comprehensive combined analysis report
   - `reports/plots/eda2_*.png` - Advanced visualizations

### Analysis Components

The EDA2 report includes:
- **Dataset Overview**: Merged dataset dimensions, alignment success rate
- **Correlation Analysis**: Pearson/Spearman correlations with statistical significance
- **Lag Analysis**: Auto-correlation of demand, cross-correlations with weather lags
- **Seasonality Analysis**: Daily/weekly patterns, seasonal decomposition
- **Feature Importance**: Mutual information scores for predictive features
- **Recommendations**: Specific guidance for feature engineering

### Running the Module

**Option 1: Standalone script**
```bash
python scripts/run_ingestion.py
```

**Option 2: As a module**
```bash
python -m src.elec_forecast_v4.data_ingestion
```

### Configuration

The module can be configured through:

1. **config.yaml** (non-secret settings):
   ```yaml
   ingestion_mode: "last_n_days"  # or "range"
   ingestion_last_n_days: 30
   http_timeout_seconds: 30
   http_max_retries: 3
   use_mock_data: true  # Set to false to use real APIs
   ```

2. **Environment variables** (override YAML settings):
   ```bash
   export INGESTION_MODE="range"
   export INGESTION_FROM="2024-01-01"
   export INGESTION_TO="2024-01-31"
   export USE_MOCK_DATA="false"
   ```

### Output

The module produces:

1. **Terminal summary** with:
   - Date range ingested
   - API sources used
   - Row counts per table
   - Storage locations
   - Data previews

2. **Files** (Parquet format):
   - `data/raw/ree.parquet` - Electricity demand data
   - `data/raw/weather.parquet` - Weather data
   - `logs/ingestion_YYYYMMDD.log` - Detailed logs

### Data Schema

**REE Demand Data** (`ree.parquet`):
- `timestamp`: Hourly timestamps
- `demand_mw`: Electricity demand in megawatts

**Weather Data** (`weather.parquet`):
- `timestamp`: Hourly timestamps
- `temperature_celsius`: Temperature in Celsius
- `humidity_percent`: Relative humidity percentage
- `precipitation_mm`: Precipitation in millimeters
- `wind_speed_kmh`: Wind speed in km/h
- `wind_direction_degrees`: Wind direction in degrees

## Configuration Details

### Ingestion Modes

1. **`last_n_days`** (default):
   - Fetches data from the last N days (default: 30)
   - End date is yesterday
   - Configure with `ingestion_last_n_days`

2. **`range`**:
   - Fetches data for a specific date range
   - Requires `ingestion_from` and `ingestion_to` (YYYY-MM-DD format)

### HTTP Settings

- `http_timeout_seconds`: Request timeout (default: 30)
- `http_max_retries`: Maximum retry attempts with exponential backoff (default: 3)

## API Information

### REE REData API
- **Endpoint**: https://api.esios.ree.es/indicators
- **Indicator**: 1001 (Electricity demand)
- **Granularity**: Hourly
- **Authentication**: None required (public API)

### Open-Meteo API
- **Endpoint**: https://api.open-meteo.com/v1/forecast
- **Location**: Madrid, Spain (40.4168, -3.7038)
- **Variables**: Temperature, humidity, precipitation, wind
- **Authentication**: None required (public API)

## Troubleshooting

### Common Issues

1. **Network timeouts**: Increase `http_timeout_seconds` in config
2. **API rate limits**: The module includes retry logic with exponential backoff
3. **Missing data**: Check the date range and API availability

### Logs

Detailed logs are written to `logs/ingestion_YYYYMMDD.log` with:
- API request details
- Data processing steps
- Error messages and stack traces
- Summary statistics

## Next Steps

After running the data ingestion, EDA, and EDA2 modules, you can proceed to:
- **Module 4**: Feature Engineering
- **Module 5**: Model Creation & Scoring
- **Module 6**: Dashboard Application

## Development

### Adding New Data Sources

To add new data sources:
1. Create a new fetch function in `data_ingestion.py`
2. Add configuration parameters to `config.py`
3. Update the `main()` function to call the new fetch function
4. Add the new data source to the summary output

### Testing

The module includes comprehensive error handling and logging. Test with:
- Different date ranges
- Network interruption scenarios
- Invalid API responses
