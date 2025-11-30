"""
Source package for HR Analytics project
"""

from .data_processing import (
    load_csv_with_numpy,
    z_score_standardize,
    train_test_split_numpy
)

from .models import (
    LogisticRegressionNumPy,
    calculate_metrics,
    cross_validate_model
)

from .visualization import (
    analyze_numerical_feature,
    analyze_categorical_feature,
    plot_training_history,
    plot_confusion_matrix
)

__version__ = '1.0.0'
__all__ = [
    'load_csv_with_numpy',
    'z_score_standardize',
    'train_test_split_numpy',
    'LogisticRegressionNumPy',
    'calculate_metrics',
    'cross_validate_model',
    'analyze_numerical_feature',
    'analyze_categorical_feature',
    'plot_training_history',
    'plot_confusion_matrix'
]