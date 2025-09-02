"""
Module 3b - Deep Exploratory Analysis

Builds on Module 3 (EDA2) by exploring second-order patterns and conditional relationships
that were visible but not fully explained in the combined dataset.

This module performs:
- Conditional joint plots (weekday/weekend, peak/off-peak)
- Interaction analysis (temperature × humidity)
- Extended lag analysis (12-48h)
- Non-linear relationship testing
- Advanced seasonality decomposition
- Feature validation with interactions
"""

from .main import main
from .conditional_analysis import ConditionalAnalyzer
from .interaction_analysis import InteractionAnalyzer
from .extended_lag_analysis import ExtendedLagAnalyzer
from .nonlinear_analysis import NonlinearAnalyzer
from .advanced_seasonality import AdvancedSeasonalityAnalyzer
from .feature_validation import FeatureValidator

__all__ = [
    'main',
    'ConditionalAnalyzer',
    'InteractionAnalyzer', 
    'ExtendedLagAnalyzer',
    'NonlinearAnalyzer',
    'AdvancedSeasonalityAnalyzer',
    'FeatureValidator'
]
