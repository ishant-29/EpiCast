"""
Binary Outbreak Classifier
Predicts whether an outbreak will occur (yes/no)
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import logging

from ..config import BINARY_CONFIG, ARTIFACTS_DIR, MODEL_CONFIG
from ..preprocessing import DataPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BinaryOutbreakClassifier:
    """
    Binary classifier for outbreak detection
    Uses ensemble of XGBoost + LightGBM + RandomForest
    """
    
    def __init__(self, use_ensemble: bool = True):
        """
        Args:
            use_ensemble: If True, uses voting ensemble. If False, uses single XGBoost.
        """
        self.use_ensemble = use_ensemble
        self.model = None
        self.calibrated_model = None
        self.threshold = 0.5
        self.feature_importance_ = None
        
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
        apply_smote: bool = True,
        calibrate: bool = True
    ):
        """
        Train the binary classifier
        
        Args:
            X_train: Training features
            y_train: Training target (0/1)
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            apply_smote: Whether to apply SMOTE resampling
            calibrate: Whether to calibrate probabilities
        """
        logger.info("="*60)
        logger.info("Training Binary Outbreak Classifier")
        logger.info("="*60)
        
        # Apply SMOTE if requested
        if apply_smote:
            preprocessor = DataPreprocessor()
            
            # OPTION 3: Add region information for stratified SMOTE
            # Load district master to get state/region info
            import pandas as pd
            from pathlib import Path
            districts_df = pd.read_csv(Path(__file__).parent.parent.parent.parent / "data/processed/district_master.csv")
            
            # Merge district_id from index if needed
            X_train_with_region = X_train.copy()
            if 'district_id' not in X_train_with_region.columns:
                # Try to get district_id from another source or skip stratification
                logger.warning("district_id not available, using non-stratified SMOTE")
                X_train_resampled, y_train_resampled = preprocessor.apply_smote(
                    X_train, y_train,
                    strategy=MODEL_CONFIG['smote_strategy'],
                    use_tomek=True
                )
            else:
                # Merge state information
                X_train_with_region = X_train_with_region.merge(
                    districts_df[['district_id', 'state_name']],
                    on='district_id',
                    how='left'
                )
                
                # Apply stratified SMOTE by state
                X_train_resampled, y_train_resampled = preprocessor.apply_smote(
                    X_train_with_region, y_train,
                    strategy=MODEL_CONFIG['smote_strategy'],
                    use_tomek=False,  # Use regular SMOTE for stratified approach
                    stratify_by_region=True,
                    region_column='state_name'
                )
                
                logger.info("Applied stratified SMOTE by state (Option 3)")
        else:
            X_train_resampled = X_train
            y_train_resampled = y_train
        
        # Train model(s)
        if self.use_ensemble:
            logger.info("Training ensemble (XGBoost + LightGBM + RandomForest)...")
            self.model = self._train_ensemble(X_train_resampled, y_train_resampled, X_val, y_val)
        else:
            logger.info("Training single XGBoost model...")
            self.model = self._train_xgboost(X_train_resampled, y_train_resampled, X_val, y_val)
        
        # Calibrate probabilities
        if calibrate and BINARY_CONFIG['use_calibration']:
            logger.info("Calibrating probabilities...")
            self.calibrated_model = DataPreprocessor.calibrate_classifier(
                self.model,
                X_train,  # Use original training data for calibration
                y_train,
                method=BINARY_CONFIG['calibration_method']
            )
        else:
            self.calibrated_model = self.model
        
        # Optimize threshold if validation set provided
        if X_val is not None and y_val is not None:
            logger.info("Optimizing decision threshold...")
            self.threshold = self._optimize_threshold(X_val, y_val)
        
        # Extract feature importance
        self._extract_feature_importance(X_train)
        
        logger.info("Training complete!")
        
        return self
    
    def _train_xgboost(self, X, y, X_val=None, y_val=None):
        """Train XGBoost classifier with early stopping"""
        params = BINARY_CONFIG['params'].copy()
        
        # Remove early stopping params from model init
        early_stopping_rounds = params.pop('early_stopping_rounds', None)
        eval_metric = params.pop('eval_metric', None)
        
        model = xgb.XGBClassifier(**params)
        
        # Train with early stopping if validation set provided
        if X_val is not None and y_val is not None and early_stopping_rounds:
            model.fit(
                X, y,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            if hasattr(model, 'best_iteration') and model.best_iteration is not None:
                logger.info(f"Early stopping at iteration {model.best_iteration}")
        else:
            model.fit(X, y)
        
        return model
    
    def _train_lightgbm(self, X, y, X_val=None, y_val=None):
        """Train LightGBM classifier with early stopping"""
        params = {
            'n_estimators': BINARY_CONFIG['params']['n_estimators'],
            'max_depth': BINARY_CONFIG['params']['max_depth'],
            'learning_rate': BINARY_CONFIG['params']['learning_rate'],
            'subsample': BINARY_CONFIG['params']['subsample'],
            'colsample_bytree': BINARY_CONFIG['params']['colsample_bytree'],
            'min_child_weight': BINARY_CONFIG['params']['min_child_weight'],
            'reg_alpha': BINARY_CONFIG['params'].get('reg_alpha', 0),
            'reg_lambda': BINARY_CONFIG['params'].get('reg_lambda', 1),
            'random_state': 42,
            'n_jobs': -1,
            'class_weight': 'balanced',
        }
        
        model = lgb.LGBMClassifier(**params)
        
        # Train with early stopping if validation set provided
        early_stopping_rounds = BINARY_CONFIG['params'].get('early_stopping_rounds')
        if X_val is not None and y_val is not None and early_stopping_rounds:
            model.fit(
                X, y,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)]
            )
        else:
            model.fit(X, y)
        
        return model
    
    def _train_random_forest(self, X, y):
        """Train Random Forest classifier"""
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        model.fit(X, y)
        return model
    
    def _train_ensemble(self, X, y, X_val=None, y_val=None):
        """Train weighted voting ensemble with early stopping"""
        from ..config import ENSEMBLE_CONFIG
        
        xgb_model = self._train_xgboost(X, y, X_val, y_val)
        lgb_model = self._train_lightgbm(X, y, X_val, y_val)
        rf_model = self._train_random_forest(X, y)
        
        # Use weighted voting if configured
        if ENSEMBLE_CONFIG.get('use_weighted_voting', False):
            weights = [
                ENSEMBLE_CONFIG['model_weights']['xgboost'],
                ENSEMBLE_CONFIG['model_weights']['lightgbm'],
                ENSEMBLE_CONFIG['model_weights']['random_forest']
            ]
            logger.info(f"Using weighted ensemble: XGB={weights[0]}, LGB={weights[1]}, RF={weights[2]}")
        else:
            weights = [2, 2, 1]  # Default: XGB and LGB get more weight
        
        ensemble = VotingClassifier(
            estimators=[
                ('xgb', xgb_model),
                ('lgb', lgb_model),
                ('rf', rf_model)
            ],
            voting='soft',  # Use probability averaging
            weights=weights
        )
        
        # Fit ensemble (already fitted, but needed for VotingClassifier)
        ensemble.fit(X, y)
        
        return ensemble
    
    def _optimize_threshold(self, X_val, y_val, target_recall: float = 0.80):
        """
        Find optimal threshold that maximizes accuracy while maintaining recall >= target
        
        Returns:
            Optimal threshold
        """
        y_proba = self.predict_proba(X_val)
        
        best_threshold = 0.5
        best_accuracy = 0
        
        # Try thresholds from 0.01 to 0.99
        for threshold in np.linspace(0.01, 0.99, 200):
            y_pred = (y_proba >= threshold).astype(int)
            recall = recall_score(y_val, y_pred)
            accuracy = accuracy_score(y_val, y_pred)
            
            # Must meet recall requirement
            if recall >= target_recall:
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_threshold = threshold
        
        logger.info(f"Optimal threshold: {best_threshold:.4f}")
        logger.info(f"  Accuracy: {best_accuracy:.4f}")
        logger.info(f"  Recall: >= {target_recall:.2f}")
        
        return best_threshold
    
    def _extract_feature_importance(self, X):
        """Extract feature importance from model"""
        if self.use_ensemble:
            # Average importance across ensemble members
            importances = []
            for name, model in self.model.named_estimators_.items():
                if hasattr(model, 'feature_importances_'):
                    importances.append(model.feature_importances_)
            
            if importances:
                self.feature_importance_ = pd.DataFrame({
                    'feature': X.columns,
                    'importance': np.mean(importances, axis=0)
                }).sort_values('importance', ascending=False)
        else:
            if hasattr(self.model, 'feature_importances_'):
                self.feature_importance_ = pd.DataFrame({
                    'feature': X.columns,
                    'importance': self.model.feature_importances_
                }).sort_values('importance', ascending=False)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict outbreak probabilities
        
        Returns:
            Array of probabilities for positive class
        """
        if self.calibrated_model is not None:
            proba = self.calibrated_model.predict_proba(X)[:, 1]
        else:
            proba = self.model.predict_proba(X)[:, 1]
        return proba
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict outbreak (0/1) using optimized threshold
        
        Returns:
            Array of binary predictions
        """
        proba = self.predict_proba(X)
        return (proba >= self.threshold).astype(int)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Evaluate model performance
        
        Returns:
            Dictionary of metrics
        """
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_proba),
            'threshold': self.threshold,
        }
        
        logger.info("Evaluation Metrics:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def save(self, filename: str = 'binary_classifier.pkl'):
        """Save model to disk"""
        path = ARTIFACTS_DIR / filename
        joblib.dump(self, path)
        logger.info(f"Model saved to {path}")
    
    @staticmethod
    def load(filename: str = 'binary_classifier.pkl'):
        """Load model from disk"""
        path = ARTIFACTS_DIR / filename
        model = joblib.load(path)
        logger.info(f"Model loaded from {path}")
        return model
