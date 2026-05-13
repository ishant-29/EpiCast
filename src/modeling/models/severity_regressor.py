"""
Severity Regressor
Predicts the number of expected cases
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import logging

from ..config import SEVERITY_CONFIG, ARTIFACTS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SeverityRegressor:
    """
    Regression model for predicting case counts
    Uses Poisson regression for count data
    """
    
    def __init__(self):
        self.model = None
        self.feature_importance_ = None
        
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        outbreak_mask: pd.Series = None
    ):
        """
        Train the severity regressor
        
        Args:
            X_train: Training features
            y_train: Training target (case counts)
            outbreak_mask: Boolean mask for outbreak samples (optional)
                          If provided, trains only on outbreak samples
        """
        logger.info("="*60)
        logger.info("Training Severity Regressor")
        logger.info("="*60)
        
        # Filter to outbreak samples if mask provided
        if outbreak_mask is not None:
            X_train_filtered = X_train[outbreak_mask]
            y_train_filtered = y_train[outbreak_mask]
            logger.info(f"Training on {len(X_train_filtered)} outbreak samples")
        else:
            X_train_filtered = X_train
            y_train_filtered = y_train
            logger.info(f"Training on all {len(X_train)} samples")
        
        # Ensure non-negative targets
        y_train_filtered = y_train_filtered.clip(lower=0)
        
        logger.info(f"Target statistics:")
        logger.info(f"  Mean: {y_train_filtered.mean():.2f}")
        logger.info(f"  Median: {y_train_filtered.median():.2f}")
        logger.info(f"  Max: {y_train_filtered.max():.0f}")
        
        # Train XGBoost with Poisson objective
        logger.info("Training XGBoost Poisson regressor...")
        params = SEVERITY_CONFIG['params'].copy()
        
        # Remove early stopping params if no validation set
        early_stopping_rounds = params.pop('early_stopping_rounds', None)
        eval_metric = params.pop('eval_metric', None)
        
        self.model = xgb.XGBRegressor(**params)
        self.model.fit(X_train_filtered, y_train_filtered)
        
        # Extract feature importance
        self._extract_feature_importance(X_train_filtered)
        
        logger.info("Training complete!")
        
        return self
    
    def _extract_feature_importance(self, X):
        """Extract feature importance from model"""
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance_ = pd.DataFrame({
                'feature': X.columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict case counts
        
        Returns:
            Array of predicted case counts (non-negative integers)
        """
        predictions = self.model.predict(X)
        
        # Ensure non-negative and round to integers
        predictions = np.maximum(predictions, 0)
        predictions = np.round(predictions).astype(int)
        
        return predictions
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series, outbreak_mask: pd.Series = None) -> dict:
        """
        Evaluate model performance
        
        Args:
            X: Features
            y: True case counts
            outbreak_mask: Optional mask to evaluate only on outbreak samples
            
        Returns:
            Dictionary of metrics
        """
        # Filter if mask provided
        if outbreak_mask is not None:
            X_filtered = X[outbreak_mask]
            y_filtered = y[outbreak_mask]
        else:
            X_filtered = X
            y_filtered = y
        
        # Predict
        y_pred = self.predict(X_filtered)
        y_true = y_filtered.values
        
        # Metrics
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        # Additional metrics for count data
        mean_true = y_true.mean()
        mean_pred = y_pred.mean()
        
        logger.info("="*60)
        logger.info("Severity Evaluation Metrics")
        logger.info("="*60)
        logger.info(f"MAE:  {mae:.2f}")
        logger.info(f"RMSE: {rmse:.2f}")
        logger.info(f"R²:   {r2:.4f}")
        logger.info(f"Mean True Cases:      {mean_true:.2f}")
        logger.info(f"Mean Predicted Cases: {mean_pred:.2f}")
        
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mean_true': mean_true,
            'mean_pred': mean_pred,
        }
        
        return metrics
    
    def save(self, filename: str = 'severity_regressor.pkl'):
        """Save model to disk"""
        path = ARTIFACTS_DIR / filename
        joblib.dump(self, path)
        logger.info(f"Model saved to {path}")
    
    @staticmethod
    def load(filename: str = 'severity_regressor.pkl'):
        """Load model from disk"""
        path = ARTIFACTS_DIR / filename
        model = joblib.load(path)
        logger.info(f"Model loaded from {path}")
        return model
