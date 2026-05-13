"""
Feature Engineering
Centralized feature extraction and validation
"""

import pandas as pd
import numpy as np
from typing import List, Tuple
import logging

from .config import ALL_FEATURES, FEATURE_GROUPS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Handles all feature engineering operations"""
    
    def __init__(self):
        self.feature_names = ALL_FEATURES
        self.feature_groups = FEATURE_GROUPS
        
    def validate_features(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate that all required features are present
        
        Returns:
            (is_valid, missing_features)
        """
        missing = [f for f in self.feature_names if f not in df.columns]
        is_valid = len(missing) == 0
        
        if not is_valid:
            logger.warning(f"Missing {len(missing)} features: {missing[:5]}...")
        
        return is_valid, missing
    
    def get_features(self, df: pd.DataFrame, fill_missing: bool = True) -> pd.DataFrame:
        """
        Extract and validate features from dataframe
        
        Args:
            df: Input dataframe
            fill_missing: Whether to fill missing values with 0
            
        Returns:
            DataFrame with only feature columns
        """
        # Check for missing features
        is_valid, missing = self.validate_features(df)
        
        if not is_valid:
            logger.error(f"Cannot extract features. Missing: {missing}")
            raise ValueError(f"Missing required features: {missing}")
        
        # Extract features in correct order
        X = df[self.feature_names].copy()
        
        # Fill missing values if requested
        if fill_missing:
            X = X.fillna(0)
            
        return X
    
    def get_feature_importance_groups(self, feature_importance: dict) -> dict:
        """
        Group feature importances by category
        
        Args:
            feature_importance: Dict of {feature_name: importance_score}
            
        Returns:
            Dict of {group_name: total_importance}
        """
        group_importance = {}
        
        for group_name, features in self.feature_groups.items():
            total = sum(feature_importance.get(f, 0) for f in features)
            group_importance[group_name] = total
            
        return group_importance
    
    def create_feature_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create summary statistics for all features
        
        Returns:
            DataFrame with feature statistics
        """
        X = self.get_features(df)
        
        summary = pd.DataFrame({
            'feature': X.columns,
            'mean': X.mean(),
            'std': X.std(),
            'min': X.min(),
            'max': X.max(),
            'missing': X.isnull().sum(),
            'missing_pct': X.isnull().sum() / len(X) * 100,
        })
        
        # Add feature group
        feature_to_group = {}
        for group, features in self.feature_groups.items():
            for f in features:
                feature_to_group[f] = group
        
        summary['group'] = summary['feature'].map(feature_to_group)
        
        return summary.sort_values('group')
    
    @staticmethod
    def check_data_quality(df: pd.DataFrame) -> dict:
        """
        Comprehensive data quality checks
        
        Returns:
            Dict with quality metrics
        """
        quality = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().sum(),
            'missing_pct': df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100,
            'duplicate_rows': df.duplicated().sum(),
            'duplicate_pct': df.duplicated().sum() / len(df) * 100,
        }
        
        # Check for infinite values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        inf_count = np.isinf(df[numeric_cols]).sum().sum()
        quality['infinite_values'] = inf_count
        
        # Check for constant columns
        constant_cols = [col for col in numeric_cols if df[col].nunique() <= 1]
        quality['constant_columns'] = len(constant_cols)
        quality['constant_column_names'] = constant_cols
        
        return quality


def load_model_data(data_type: str = 'binary') -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load preprocessed data for modeling
    
    Args:
        data_type: 'binary' or 'multiclass'
        
    Returns:
        (features_df, target_series)
    """
    from .config import PROCESSED_DIR
    
    if data_type == 'binary':
        df = pd.read_csv(PROCESSED_DIR / 'model_input.csv')
        target = df['outbreak_flag']
    elif data_type == 'multiclass':
        df = pd.read_csv(PROCESSED_DIR / 'model_input_multiclass.csv')
        target = df['disease_category']
    else:
        raise ValueError(f"Unknown data_type: {data_type}")
    
    logger.info(f"Loaded {data_type} data: {df.shape}")
    
    return df, target


def prepare_training_data(
    df: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.20,
    stratify: bool = True,
    random_state: int = 42,
    preserve_district_id: bool = False  # NEW - Option 3
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepare data for training with train/test split
    
    Args:
        preserve_district_id: If True, keeps district_id in features for stratified SMOTE
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split
    
    # Extract features
    engineer = FeatureEngineer()
    X = engineer.get_features(df)
    
    # Preserve district_id if requested (for stratified SMOTE)
    if preserve_district_id and 'district_id' in df.columns:
        X['district_id'] = df['district_id'].values
    
    # Split
    stratify_on = target if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, target,
        test_size=test_size,
        stratify=stratify_on,
        random_state=random_state
    )
    
    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")
    logger.info(f"Train target distribution:\n{y_train.value_counts()}")
    
    return X_train, X_test, y_train, y_test
