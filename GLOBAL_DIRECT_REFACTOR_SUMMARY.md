# Global Direct Model Refactor Summary

## Overview

This document summarizes the major refactor to implement a **Global Direct Model** with **issue-time lags** for electricity demand forecasting. This refactor addresses the fundamental feature engineering mismatch between training and forecasting that was causing poor performance.

## Key Changes

### 1. Feature Engineering (`feature_engineering.py`)

**Before**: Target-time lags (features computed at prediction time)
- `demand_lag_1h = y[t+h-1]` (demand 1 hour before target time)
- Features dependent on future information
- Different feature engineering for training vs forecasting

**After**: Issue-time lags (features computed at forecast issue time)
- `demand_lag_1h = y[t0-1]` (demand 1 hour before issue time)
- All features known at issue time (t0)
- **Unified feature engineering** for training and forecasting

**New Features**:
- Issue-time demand lags: `[1, 2, 3, 6, 12, 24, 48, 168]` hours
- Calendar features for target time (t0+h)
- Weather features for target time (t0+h)
- Horizon feature (integer hours ahead)
- No target-time lags or future-dependent features

### 2. Model Training (`model_training.py`)

**Before**: Per-horizon models
- 72 separate models (one per horizon)
- Complex model management and loading
- Inconsistent performance across horizons

**After**: Single global model
- One model trained on all horizons
- Model learns horizon interactions implicitly
- Simplified model management
- Consistent feature engineering

**Training Process**:
- Stack all (issue_time, horizon) combinations
- Single global LightGBM regressor
- Proper temporal validation (no data leakage)
- Sample weighting for longer horizons

### 3. Scoring (`scoring/engine.py`)

**Before**: Complex per-horizon model loading and prediction
- Load multiple horizon models
- Match horizons to models
- Feature engineering mismatch

**After**: Simple global model prediction
- Load single global model
- Use unified feature builder
- No feature engineering mismatch

**Forecasting Process**:
- Compute issue-time lags once at t0
- For each horizon h: create features using unified builder
- Call global model to get prediction ŷ(t0,h)

### 4. Configuration (`config.yaml`)

**New Settings**:
```yaml
model_type: "global_direct"  # Model architecture
issue_time_lags: [1, 2, 3, 6, 12, 24, 48, 168]  # Issue-time lags
```

## Benefits

### 1. **Eliminates Feature Engineering Mismatch**
- Training and forecasting use identical feature engineering
- No more "simplified" features during forecasting
- Consistent feature distributions

### 2. **Simplified Architecture**
- Single model instead of 72 models
- Unified feature builder
- Easier deployment and maintenance

### 3. **Better Performance**
- Model learns horizon interactions naturally
- No artificial horizon boundaries
- More data for training (all horizons combined)

### 4. **Improved Robustness**
- No complex model matching logic
- Consistent feature engineering
- Easier debugging and monitoring

## Implementation Details

### Feature Engineering
```python
class GlobalDirectFeatureEngineer:
    def create_features_unified(self, demand_df, weather_df, 
                               issue_times=None, horizons=None):
        # Creates features for each (issue_time, horizon) combination
        # All features computed at issue time (t0)
        # Target time = issue_time + horizon
```

### Model Training
```python
class GlobalDirectModelTrainer:
    def _train_global_model(self, X, y, timestamps, params):
        # Train single global model on stacked dataset
        # Proper temporal validation
        # Sample weighting for horizon balance
```

### Scoring
```python
class GlobalDirectScoringEngine:
    def _generate_forecasts(self, model, raw_data, model_metadata):
        # Use unified feature builder
        # Single model prediction for all horizons
        # No feature engineering mismatch
```

## Migration Path

### Phase 1: Implementation ✅
- [x] Implement unified feature engineering
- [x] Create global direct model training
- [x] Update scoring engine
- [x] Add configuration support
- [x] Create test suite

### Phase 2: Training & Validation
- [ ] Run feature engineering with new approach
- [ ] Train global direct model
- [ ] Compare performance vs per-horizon models
- [ ] Validate feature consistency

### Phase 3: Production Deployment
- [ ] Update dashboard to use new model
- [ ] Deploy new scoring pipeline
- [ ] Monitor performance improvements
- [ ] Remove legacy code (optional)

## Testing

The refactor includes comprehensive tests:
- Feature engineering consistency
- Model training compatibility
- Scoring pipeline functionality
- Feature consistency between training and forecasting

Run tests with:
```bash
python scripts/test_global_direct.py
```

## Files Modified

### Core Implementation
- `src/elec_forecast_v4/feature_engineering.py` - New GlobalDirectFeatureEngineer
- `src/elec_forecast_v4/model_training.py` - New GlobalDirectModelTrainer
- `src/elec_forecast_v4/scoring/engine.py` - New GlobalDirectScoringEngine
- `src/elec_forecast_v4/scoring/__init__.py` - Updated imports
- `src/elec_forecast_v4/scoring.py` - Updated main function

### Configuration
- `config.yaml` - Added model_type and issue_time_lags
- `src/elec_forecast_v4/config.py` - Added new config fields

### Testing
- `scripts/test_global_direct.py` - Comprehensive test suite

## Expected Performance Improvements

1. **Elimination of Feature Mismatch**: Should resolve the poor forecasting performance
2. **Better Horizon Consistency**: Single model learns across all horizons
3. **Simplified Maintenance**: Easier to debug and improve
4. **Improved Robustness**: More consistent predictions

## Next Steps

1. **Run Feature Engineering**: Generate features using the new approach
2. **Train Global Model**: Train the new global direct model
3. **Compare Performance**: Evaluate against previous per-horizon approach
4. **Update Dashboard**: Ensure dashboard works with new model
5. **Monitor Results**: Track performance improvements in production

## Rollback Plan

The refactor maintains backward compatibility:
- Legacy models can still be loaded
- Configuration supports multiple model types
- Old scoring engine remains available
- Gradual migration possible

## Conclusion

This refactor addresses the fundamental issue of feature engineering mismatch between training and forecasting. By using issue-time lags and a single global model, we eliminate the complexity and inconsistency that was causing poor performance. The new approach is simpler, more robust, and should provide significantly better forecasting results.
