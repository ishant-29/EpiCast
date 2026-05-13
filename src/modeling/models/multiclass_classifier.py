"""
Multiclass Disease Classifier
Predicts which specific disease will occur
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import logging

from ..config import MULTICLASS_CONFIG, ARTIFACTS_DIR, MODEL_CONFIG
from ..preprocessing import DataPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MulticlassClassifier:
    """
    Multiclass classifier for disease type prediction
    Predicts which specific disease will occur
    """
    
    def __init__(self):
        self.model = None
        self.label_mapping = None
        self.feature_importance_ = None
        
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        consolidate_rare: bool = True,
        use_sample_weights: bool = True
    ):
        """
        Train the multiclass classifier
        
        Args:
            X_train: Training features
            y_train: Training target (disease names)
            consolidate_rare: Whether to consolidate rare diseases
            use_sample_weights: Whether to use sample weights for imbalance
        """
        logger.info("="*60)
        logger.info("Training Multiclass Disease Classifier")
        logger.info("="*60)
        
        preprocessor = DataPreprocessor()
        
        # Consolidate rare diseases
        if consolidate_rare:
            y_train = preprocessor.consolidate_rare_classes(
                y_train,
                min_samples=MODEL_CONFIG['min_disease_samples'],
                rare_class_name='Other Diseases'
            )
        
        # Encode labels
        y_train_encoded, _, self.label_mapping = preprocessor.encode_labels(
            y_train,
            save_encoder=True
        )
        
        logger.info(f"Training on {len(self.label_mapping)} disease classes")
        
        # Compute sample weights if requested
        sample_weights = None
        if use_sample_weights and MULTICLASS_CONFIG['use_sample_weights']:
            sample_weights = preprocessor.compute_sample_weights(y_train, method='balanced')
        
        # Update config with number of classes
        params = MULTICLASS_CONFIG['params'].copy()
        params['num_class'] = len(self.label_mapping)
        
        # Remove early stopping params if no validation set
        early_stopping_rounds = params.pop('early_stopping_rounds', None)
        eval_metric = params.pop('eval_metric', None)
        
        # Train XGBoost multiclass
        logger.info("Training XGBoost multiclass model...")
        self.model = xgb.XGBClassifier(**params)
        
        if sample_weights is not None:
            self.model.fit(X_train, y_train_encoded, sample_weight=sample_weights)
        else:
            self.model.fit(X_train, y_train_encoded)
        
        # Extract feature importance
        self._extract_feature_importance(X_train)
        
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
        Predict disease class
        
        Returns:
            Array of disease names
        """
        y_pred_encoded = self.model.predict(X)
        
        # Decode back to disease names
        preprocessor = DataPreprocessor()
        preprocessor.label_encoder = joblib.load(ARTIFACTS_DIR / 'label_encoder.pkl')
        y_pred = preprocessor.label_encoder.inverse_transform(y_pred_encoded)
        
        return y_pred
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict disease probabilities
        
        Returns:
            Array of shape (n_samples, n_classes) with probabilities
        """
        return self.model.predict_proba(X)
    
    def predict_top_disease(self, X: pd.DataFrame) -> tuple:
        """
        Predict top disease and its probability
        
        Returns:
            (disease_names, probabilities)
        """
        proba = self.predict_proba(X)
        top_class_idx = np.argmax(proba, axis=1)
        top_proba = np.max(proba, axis=1)
        
        # Decode to disease names
        preprocessor = DataPreprocessor()
        preprocessor.label_encoder = joblib.load(ARTIFACTS_DIR / 'label_encoder.pkl')
        top_diseases = preprocessor.label_encoder.inverse_transform(top_class_idx)
        
        return top_diseases, top_proba
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Evaluate model performance
        
        Returns:
            Dictionary of metrics
        """
        # Consolidate rare classes in y_true to match training
        preprocessor = DataPreprocessor()
        y_consolidated = preprocessor.consolidate_rare_classes(
            y,
            min_samples=MODEL_CONFIG['min_disease_samples'],
            rare_class_name='Other Diseases'
        )
        
        # Encode
        preprocessor.label_encoder = joblib.load(ARTIFACTS_DIR / 'label_encoder.pkl')
        y_true_encoded = preprocessor.label_encoder.transform(y_consolidated)
        
        # Predict
        y_pred_encoded = self.model.predict(X)
        
        # Metrics
        accuracy = accuracy_score(y_true_encoded, y_pred_encoded)
        
        logger.info("="*60)
        logger.info("Multiclass Evaluation Metrics")
        logger.info("="*60)
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info("\nClassification Report:")
        logger.info(classification_report(
            y_true_encoded,
            y_pred_encoded,
            target_names=list(self.label_mapping.values()),
            zero_division=0
        ))
        
        metrics = {
            'accuracy': accuracy,
            'n_classes': len(self.label_mapping),
            'label_mapping': self.label_mapping,
        }
        
        return metrics
    
    def save(self, filename: str = 'multiclass_classifier.pkl'):
        """Save model to disk"""
        path = ARTIFACTS_DIR / filename
        joblib.dump(self, path)
        logger.info(f"Model saved to {path}")
    
    @staticmethod
    def load(filename: str = 'multiclass_classifier.pkl'):
        """Load model from disk"""
        path = ARTIFACTS_DIR / filename
        model = joblib.load(path)
        logger.info(f"Model loaded from {path}")
        return model
