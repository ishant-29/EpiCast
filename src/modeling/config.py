"""
Modeling Configuration
Centralized settings for all ML models
"""

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"

# Ensure artifacts directory exists
ARTIFACTS_DIR.mkdir(exist_ok=True)

# Model Configuration
MODEL_CONFIG = {
    # Random seed for reproducibility
    'random_state': 42,
    
    # Train/test split
    'test_size': 0.20,
    'train_end_year': 2025,
    
    # Class imbalance handling (MAXIMUM PERFORMANCE - FULL BALANCE)
    'smote_strategy': 1.0,  # Resample minority to 100% of majority (FULLY BALANCED)
    'smote_k_neighbors': 5,  # Standard value for diversity
    'use_cost_sensitive': True,  # NEW - penalize false negatives more
    'false_negative_cost': 5.0,  # NEW - missing an outbreak is 5x worse than false alarm
    
    # Feature engineering
    'sequence_length': 12,  # weeks for temporal features
    'n_spatial_neighbors': 5,
    
    # Risk thresholds (percentile-based for better distribution)
    'high_risk_percentile': 95,  # Top 5% are high risk
    'medium_risk_percentile': 80,  # Top 20% are medium/high risk
    
    # Disease categories
    'min_disease_samples': 100,  # Consolidate diseases with < 100 samples
    'top_n_diseases': 15,
}

# Binary Classifier (Outbreak Detection) - MAXIMUM PERFORMANCE
BINARY_CONFIG = {
    'model_type': 'xgboost',
    'params': {
        'n_estimators': 2500,  # Increased from 1500 for more capacity
        'max_depth': 15,  # Increased from 12 for deeper trees
        'learning_rate': 0.01,  # Decreased from 0.02 for finer learning
        'subsample': 0.9,  # Increased from 0.85
        'colsample_bytree': 0.9,  # Increased from 0.85
        'colsample_bylevel': 0.9,  # NEW - column sampling per level
        'colsample_bynode': 0.9,  # NEW - column sampling per node
        'min_child_weight': 3,  # Decreased from 5 for more splits
        'gamma': 0.3,  # Increased from 0.2 for more regularization
        'reg_alpha': 0.2,  # Increased L1 regularization
        'reg_lambda': 2.0,  # Increased L2 regularization
        'scale_pos_weight': 10.0,  # Handle imbalance
        'max_delta_step': 1,  # NEW - helps with imbalanced data
        'random_state': 42,
        'n_jobs': -1,
        'tree_method': 'hist',
        'early_stopping_rounds': 150,  # Increased from 100
        'eval_metric': 'auc',
    },
    'use_calibration': True,
    'calibration_method': 'isotonic',
    'use_focal_loss': True,  # NEW - better for imbalanced data
}

# Multiclass Classifier (Disease Type) - MAXIMUM PERFORMANCE
MULTICLASS_CONFIG = {
    'model_type': 'xgboost',
    'params': {
        'objective': 'multi:softprob',
        'n_estimators': 1500,  # Increased from 800
        'max_depth': 12,  # Increased from 10
        'learning_rate': 0.01,  # Decreased from 0.02
        'subsample': 0.9,  # Increased from 0.85
        'colsample_bytree': 0.9,  # Increased from 0.85
        'colsample_bylevel': 0.9,  # NEW
        'colsample_bynode': 0.9,  # NEW
        'min_child_weight': 2,  # Decreased from 3
        'gamma': 0.2,  # Increased from 0.15
        'reg_alpha': 0.1,  # Increased from 0.05
        'reg_lambda': 1.0,  # Increased from 0.5
        'random_state': 42,
        'n_jobs': -1,
        'tree_method': 'hist',
        'early_stopping_rounds': 150,  # Increased from 100
        'eval_metric': 'mlogloss',
    },
    'use_sample_weights': True,
}

# Severity Regressor (Case Count) - MAXIMUM PERFORMANCE
SEVERITY_CONFIG = {
    'model_type': 'xgboost',
    'params': {
        'objective': 'count:poisson',
        'n_estimators': 1000,  # Increased from 600
        'max_depth': 10,  # Increased from 8
        'learning_rate': 0.01,  # Decreased from 0.02
        'subsample': 0.9,  # Increased from 0.85
        'colsample_bytree': 0.9,  # Increased from 0.85
        'colsample_bylevel': 0.9,  # NEW
        'colsample_bynode': 0.9,  # NEW
        'min_child_weight': 2,  # Decreased from 3
        'gamma': 0.2,  # Increased from 0.15
        'reg_alpha': 0.1,  # Increased from 0.05
        'reg_lambda': 1.0,  # Increased from 0.5
        'random_state': 42,
        'n_jobs': -1,
        'tree_method': 'hist',
        'early_stopping_rounds': 150,  # Increased from 100
        'eval_metric': 'rmse',
    },
}

# Ensemble Configuration - AGGRESSIVE STACKING
ENSEMBLE_CONFIG = {
    'use_stacking': True,
    'use_weighted_voting': True,  # NEW - weight models by performance
    'meta_learner': 'xgboost',  # Changed from 'logistic' for more power
    'voting': 'soft',  # Use probability averaging
    'model_weights': {  # NEW - weight better models more
        'xgboost': 0.5,
        'lightgbm': 0.3,
        'random_forest': 0.2,
    },
}

# Feature Groups
FEATURE_GROUPS = {
    'demographic': [
        'population_density',
        'urban_percent',
    ],
    'weather': [
        'temp_avg_weekly',
        'rain_weekly',
        'humidity_weekly',
        'rain_lag1', 'rain_lag2', 'rain_lag3',
        'temp_lag1', 'temp_lag2',
        'rain_4week_sum', 'rain_8week_sum',
        'temp_4week_mean',
        'rain_anomaly', 'temp_anomaly',
    ],
    'temporal': [
        'season_sin', 'season_cos',
        'outbreak_lag1', 'outbreak_lag2',
        'outbreak_count_4w', 'outbreak_count_8w',
        'outbreak_any_4w', 'outbreak_any_8w',
        'endemicity_score',
        'weeks_since_last_outbreak',
        'district_historical_rate',  # NEW - Option 4
        'state_historical_rate',  # NEW - Option 4
        'district_relative_risk',  # NEW - Option 4
    ],
    'spatial': [
        'neighbor_outbreak_lag1',
        'neighbor_outbreak_count_4w',
        'risk_cluster_id',
        'graph_eigenvector',
        'graph_pagerank',
        'graph_closeness',
        'graph_clustering',
        'graph_degree',
    ],
    'engineered': [
        'rain_x_temp',
        'temp_x_humidity',
        'rain_x_humidity',
        'is_monsoon',
        'vector_suitability_index',
        'density_x_outbreak_lag1',
        'rain_anomaly_x_density',
    ],
}

# All features (order matters for consistency)
ALL_FEATURES = (
    FEATURE_GROUPS['demographic'] +
    FEATURE_GROUPS['weather'] +
    FEATURE_GROUPS['temporal'] +
    FEATURE_GROUPS['spatial'] +
    FEATURE_GROUPS['engineered']
)

# Evaluation metrics
METRICS = {
    'binary': ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc'],
    'multiclass': ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro'],
    'regression': ['mae', 'rmse', 'r2'],
}

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
