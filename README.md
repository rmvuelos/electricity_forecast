# Electricity Forecasting System for Spain

A **short-term electricity consumption forecasting system** that predicts **72 hours ahead** at hourly resolution using demand and weather data.

## 🚀 Quick Start

1. **Activate environment**:
   ```bash
   # Windows
   venv\Scripts\activate
   
   # Unix/MacOS
   source venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the full pipeline**:
   ```bash
   python scripts/run_ingestion.py      # Fetch data
   python scripts/run_eda.py            # Analyze data
   python scripts/run_eda2.py           # Cross-dataset analysis
   python scripts/run_feature_engineering.py  # Create features
   python scripts/run_model_training.py       # Train model
   python scripts/run_scoring.py              # Generate forecasts
   python scripts/run_dashboard.py            # Launch dashboard
   ```

## 📊 What It Does

- **Ingests** electricity demand from Spain's REE API and weather from Open-Meteo
- **Analyzes** data quality and relationships between demand and weather
- **Trains** a LightGBM model to forecast 72 hours ahead
- **Provides** an interactive dashboard showing forecasts and model performance

## 🏗️ Architecture

The system follows a **modular pipeline** where each module can run independently:

```
[Data Sources] → [Ingestion] → [EDA] → [Feature Engineering] → [Training] → [Scoring] → [Dashboard]
```

## 📁 Project Structure

```
electricity_forecast/
├── src/electricity_forecast/          # Core modules
├── scripts/                        # Standalone execution scripts
├── data/                          # Raw and processed data
├── models/                        # Trained models
├── reports/                       # Analysis reports and metrics
├── config.yaml                    # Configuration (non-secrets)
├── .env                          # Environment variables (secrets)
└── requirements.txt              # Dependencies
```

## 🔧 Configuration

The system uses a **centralized configuration** approach:

- **Non-secrets** → `config.yaml` (paths, model parameters, etc.)
- **Secrets** → `.env` file (API keys, database credentials)
- **Combined** → Single settings object at startup

Copy `env.example` to `.env` and customize as needed.

## 📋 Module Overview

### 1. **Data Ingestion** (`run_ingestion.py`)
- Fetches electricity demand from REE REData API
- Fetches weather data from Open-Meteo (Madrid location)
- Stores data in Parquet format
- **Output**: `data/raw/ree.parquet`, `data/raw/weather.parquet`

### 2. **EDA** (`run_eda.py`)
- Schema-agnostic exploratory data analysis
- Generates HTML reports for each dataset
- **Output**: `reports/{dataset}_eda_report.html`

### 3. **Cross-Dataset Analysis** (`run_eda2.py`)
- Analyzes relationships between demand and weather
- Identifies predictive patterns and seasonality
- **Output**: `reports/eda2.html`

### 4. **Feature Engineering** (`run_feature_engineering.py`)
- Creates curated feature set for forecasting
- Includes calendar features, Fourier terms, lags, and weather
- **Output**: `data/processed/features.parquet`

### 5. **Model Training** (`run_model_training.py`)
- Trains LightGBM model for 72-hour forecasting
- Optional hyperparameter tuning with Optuna
- **Output**: `models/model_*.pkl`, `reports/model_training.html`

### 6. **Scoring & Evaluation** (`run_scoring.py`)
- Generates 72-hour forecasts
- Evaluates performance on recent data
- **Output**: `data/forecasts/`, `reports/scoring_evaluation.html`

### 7. **Dashboard** (`run_dashboard.py`)
- Interactive Streamlit application
- Shows forecasts, metrics, and model diagnostics
- **Access**: http://localhost:8501

## 📈 Key Features

- **72-hour forecasting** at hourly resolution
- **Weather integration** for improved accuracy
- **Automated pipeline** with independent modules
- **Comprehensive reporting** with HTML and visualizations
- **Interactive dashboard** for end users
- **Baseline comparisons** (naïve, seasonal-naïve)

## 🎯 Use Cases

- **Grid operators**: Short-term demand planning
- **Energy traders**: Market forecasting
- **Researchers**: Electricity demand analysis
- **Students**: Machine learning pipeline example

## 🔍 Data Sources

- **REE REData API**: Spain's electricity demand (hourly)
- **Open-Meteo**: Weather data for Madrid (hourly)
- **Fallback**: Mock data generation for testing

## 📊 Model Performance

The system evaluates performance using:
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Square Error)
- **Baseline comparison** against naïve forecasts
- **Horizon-specific metrics** (1-72 hours ahead)

## 🚨 Troubleshooting

### Common Issues

1. **Network timeouts**: Increase `http_timeout_seconds` in config
2. **API rate limits**: Built-in retry logic with exponential backoff
3. **Missing data**: Check date ranges and API availability

### Logs

Detailed logs are written to `logs/` with timestamps:
- `logs/ingestion_YYYYMMDD.log`
- `logs/eda_YYYYMMDD.log`
- `logs/training_YYYYMMDD.log`

## 🔄 Development

### Adding New Data Sources

1. Create fetch function in `data_ingestion.py`
2. Add configuration parameters to `config.py`
3. Update main ingestion function
4. Add to summary output

### Testing

Each module includes comprehensive error handling and logging. Test with:
- Different date ranges
- Network interruption scenarios
- Invalid API responses

## 📚 API Information

### REE REData API
- **Endpoint**: https://api.esios.ree.es/indicators
- **Indicator**: 1001 (Electricity demand)
- **Authentication**: None required (public)

### Open-Meteo API
- **Endpoint**: https://api.open-meteo.com/v1/forecast
- **Location**: Madrid, Spain (40.4168, -3.7038)
- **Authentication**: None required (public)

## 🤝 Contributing

1. Follow the modular architecture
2. Keep functions under ~50 lines
3. Separate side effects from pure logic
4. Use centralized configuration
5. Add comprehensive logging

## 📄 License

This project is for educational and research purposes.

---

**Need help?** Check the logs in `logs/` directory or run individual modules to isolate issues.
