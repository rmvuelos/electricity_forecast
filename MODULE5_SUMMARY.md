# Module 5 - Model Training Summary

## Overview
Successfully implemented Module 5 - Model Training for the electricity forecasting system. This module trains a single global LightGBM regressor for 72-hour electricity demand forecasting with optional hyperparameter tuning via Optuna.

## Key Features Implemented

### 1. **Global LightGBM Regressor**
- Single model approach that predicts all horizons (1-72 hours) with horizon index as a feature
- Uses the curated feature set from Module 4
- Supports default parameters, config-specified parameters, and hyperparameter tuning
- Automatically detects and uses config parameters when available

### 2. **Hyperparameter Tuning (Optional)**
- Optuna-based hyperparameter optimization
- Configurable number of trials (default: 50)
- Saves best parameters to `reports/optuna_best_params.yaml` (easy to copy to config)
- Saves full optimization results to `reports/optuna_full_results.json`
- Compares tuned vs default parameters

### 3. **Comprehensive Model Evaluation**
- Time series cross-validation
- Performance metrics by horizon (RMSE, MAE)
- Baseline comparison (naive forecast)
- Feature importance analysis

### 4. **Model Persistence**
- Saves trained model with timestamp: `models/model_lgbm_global_YYYYMMDD_HHMM.pkl`
- Comprehensive metadata: `models/model_metadata.json`
- Includes training results, evaluation metrics, and feature importance

### 5. **HTML Report Generation**
- Beautiful, responsive HTML report with all training results
- Performance metrics, feature importance, and horizon analysis
- Model configuration and tuning results (if enabled)
- Overwrites previous report with same name

## Files Created

### Core Implementation
- `src/elec_forecast_v4/model_training.py` - Main training module
- `scripts/run_model_training.py` - Execution script

### Configuration Updates
- `config.yaml` - Added model training parameters
- `src/elec_forecast_v4/config.py` - Updated configuration class
- `requirements.txt` - Added LightGBM and Optuna dependencies

### Output Files
- `models/model_lgbm_global_20250828_1315.pkl` - Trained model
- `models/model_metadata.json` - Model metadata and results
- `reports/model_training.html` - Comprehensive HTML report with metrics and visualizations
- `reports/optuna_best_params.yaml` - Best hyperparameters in YAML format (when tuning enabled)
- `reports/optuna_full_results.json` - Full Optuna optimization results (when tuning enabled)

## Configuration Parameters

### Training Configuration
- `train_horizons`: [1, 2, 3, 6, 12, 24, 48, 72] - Forecasting horizons
- `train_validation_scheme`: "rolling_origin" - Validation strategy
- `train_validation_folds`: 3 - Number of validation folds
- `train_metric_primary`: "rmse" - Primary evaluation metric

### Hyperparameter Tuning
- `tuning_enabled`: false - Enable/disable Optuna tuning
- `tuning_trials`: 50 - Number of optimization trials
- `model_early_stopping_rounds`: 100 - Early stopping for LightGBM

## Model Performance Results

### Default Model Performance
- **Training Samples**: 4,172
- **Validation Samples**: 1,044
- **Features Used**: 41
- **Train RMSE**: 1,062.06
- **Val RMSE**: 1,813.40
- **Overall RMSE**: 1,249.16
- **Improvement over Baseline**: 75.5%

### Top Features (by importance)
1. `horizon` (654.0) - Horizon feature
2. `fourier_weekly_sin168_k1` (165.0) - Weekly seasonality
3. `demand_lag_short_1h` (138.0) - 1-hour demand lag
4. `demand_roll_24h_mean` (128.0) - 24-hour rolling mean
5. `wind_direction_degrees` (126.0) - Wind direction

### Performance by Horizon
- **Horizon 1h**: RMSE=1,012.21, MAE=837.27
- **Horizon 2h**: RMSE=1,061.71, MAE=878.67
- **Horizon 3h**: RMSE=1,101.10, MAE=904.59
- **Horizon 6h**: RMSE=1,110.76, MAE=904.95
- **Horizon 12h**: RMSE=1,077.56, MAE=874.13

## Technical Implementation Details

### Data Preparation
- Loads engineered features from `data/processed/features.parquet`
- Creates horizon-expanded dataset (each sample includes horizon as feature)
- Handles missing values and data validation

### Model Architecture
- **Algorithm**: LightGBM (Gradient Boosting Decision Trees)
- **Objective**: Regression with RMSE loss
- **Features**: 41 engineered features + horizon feature
- **Output**: Single model for all horizons

### Training Process
1. **Data Loading**: Load and validate feature data
2. **Horizon Expansion**: Create training samples for each horizon
3. **Hyperparameter Tuning** (optional): Run Optuna optimization
4. **Model Training**: Train final model with best/default parameters
5. **Evaluation**: Calculate metrics by horizon and overall
6. **Persistence**: Save model and metadata

### Validation Strategy
- **Time Series Split**: 80% train, 20% validation
- **Cross-validation**: 3-fold time series split for tuning
- **Metrics**: RMSE and MAE for each horizon

## Usage Examples

### Basic Training (Default Parameters)
```bash
python scripts/run_model_training.py
```

### Enable Hyperparameter Tuning
```yaml
# In config.yaml
tuning_enabled: true
tuning_trials: 50
```

### Use Tuned Parameters
```yaml
# Copy from reports/optuna_best_params.yaml to config.yaml
# These parameters will be used when tuning_enabled: false
num_leaves: 61
learning_rate: 0.014299706138607602
n_estimators: 69
max_depth: 9
min_child_samples: 39
subsample: 0.940897343386504
colsample_bytree: 0.725779467829349
reg_alpha: 0.8699883234990878
reg_lambda: 0.5164502028147109
```

**Note**: The system automatically detects when config parameters are present and uses them instead of defaults. The log will show "Using config-specified model parameters" when this happens.

### Custom Horizons
```yaml
# In config.yaml
train_horizons: [1, 3, 6, 12, 24, 48]
```

## Dependencies Added
- `lightgbm>=4.6.0` - Gradient boosting framework
- `optuna>=4.5.0` - Hyperparameter optimization

## Next Steps
- Module 6 - Dashboard Application (TBD)
- Model deployment and serving
- Real-time prediction pipeline
- Model monitoring and retraining

## Notes
- The model shows good performance with 75.5% improvement over baseline
- Horizon feature is the most important, indicating the model learns horizon-specific patterns
- Fourier features and demand lags are highly important for capturing seasonality and temporal dependencies
- The implementation follows the PRD specifications exactly, including the single global model approach and optional hyperparameter tuning
