"""
Hybrid ML + DL Ensemble
Combines XGBoost/LightGBM with LSTM/Transformer for maximum accuracy
"""

import numpy as np
import pandas as pd
import logging
from typing import Tuple, Optional

from .binary_classifier import BinaryOutbreakClassifier
from .deep_learning import DeepLearningClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridMLDLEnsemble:
    """
    Hybrid ensemble combining:
    - ML models (XGBoost, LightGBM, RandomForest) - good for tabular data
    - DL models (LSTM, Transformer, TCN) - good for temporal patterns
    """
    
    def __init__(self, use_lstm=True, use_transformer=True, use_tcn=False):
        """
        Args:
            use_lstm: Include LSTM model
            use_transformer: Include Transformer model
            use_tcn: Include TCN model
        """
        self.ml_model = None
        self.lstm_model = None
        self.transformer_model = None
        self.tcn_model = None
        
        self.use_lstm = use_lstm
        self.use_transformer = use_transformer
        self.use_tcn = use_tcn
        
        # Ensemble weights (learned during training)
        self.weights = {
            'ml': 0.5,  # ML models are strong on tabular data
            'lstm': 0.25,  # LSTM captures temporal patterns
            'transformer': 0.25,  # Transformer captures long-range dependencies
            'tcn': 0.0,  # TCN (optional)
        }
        
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        apply_smote: bool = True,
        calibrate: bool = True,
        dl_epochs: int = 100
    ):
        """
        Train all models in the hybrid ensemble
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            apply_smote: Apply SMOTE to ML model
            calibrate: Calibrate ML model
            dl_epochs: Number of epochs for DL models
        """
        logger.info("="*80)
        logger.info("Training Hybrid ML+DL Ensemble")
        logger.info("="*80)
        
        # 1. Train ML model (XGBoost + LightGBM + RF)
        logger.info("\n[1/4] Training ML Ensemble (XGBoost + LightGBM + RF)...")
        self.ml_model = BinaryOutbreakClassifier(use_ensemble=True)
        self.ml_model.train(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
            apply_smote=apply_smote,
            calibrate=calibrate
        )
        
        # Convert to numpy for DL models
        X_train_np = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
        y_train_np = y_train.values if isinstance(y_train, pd.Series) else y_train
        
        X_val_np = None
        y_val_np = None
        if X_val is not None:
            X_val_np = X_val.values if isinstance(X_val, pd.DataFrame) else X_val
            y_val_np = y_val.values if isinstance(y_val, pd.Series) else y_val
        
        # 2. Train LSTM model
        if self.use_lstm:
            logger.info("\n[2/4] Training LSTM Model...")
            self.lstm_model = DeepLearningClassifier(model_type='lstm', sequence_length=12)
            self.lstm_model.train(
                X_train_np, y_train_np,
                X_val=X_val_np, y_val=y_val_np,
                epochs=dl_epochs,
                batch_size=256,
                learning_rate=0.001
            )
        
        # 3. Train Transformer model
        if self.use_transformer:
            logger.info("\n[3/4] Training Transformer Model...")
            self.transformer_model = DeepLearningClassifier(model_type='transformer', sequence_length=12)
            self.transformer_model.train(
                X_train_np, y_train_np,
                X_val=X_val_np, y_val=y_val_np,
                epochs=dl_epochs,
                batch_size=256,
                learning_rate=0.001
            )
        
        # 4. Train TCN model (optional)
        if self.use_tcn:
            logger.info("\n[4/4] Training TCN Model...")
            self.tcn_model = DeepLearningClassifier(model_type='tcn', sequence_length=12)
            self.tcn_model.train(
                X_train_np, y_train_np,
                X_val=X_val_np, y_val=y_val_np,
                epochs=dl_epochs,
                batch_size=256,
                learning_rate=0.001
            )
        
        # 5. Optimize ensemble weights on validation set
        if X_val is not None and y_val is not None:
            logger.info("\n[5/5] Optimizing ensemble weights...")
            self._optimize_weights(X_val, y_val)
        
        logger.info("\n" + "="*80)
        logger.info("Hybrid Ensemble Training Complete!")
        logger.info(f"Final weights: {self.weights}")
        logger.info("="*80)
        
    def _optimize_weights(self, X_val, y_val):
        """Optimize ensemble weights using validation set"""
        from sklearn.metrics import roc_auc_score
        
        # Get predictions from each model
        ml_proba = self.ml_model.predict_proba(X_val)
        
        lstm_proba = None
        if self.lstm_model:
            X_val_np = X_val.values if isinstance(X_val, pd.DataFrame) else X_val
            lstm_proba = self.lstm_model.predict_proba(X_val_np)
        
        transformer_proba = None
        if self.transformer_model:
            X_val_np = X_val.values if isinstance(X_val, pd.DataFrame) else X_val
            transformer_proba = self.transformer_model.predict_proba(X_val_np)
        
        tcn_proba = None
        if self.tcn_model:
            X_val_np = X_val.values if isinstance(X_val, pd.DataFrame) else X_val
            tcn_proba = self.tcn_model.predict_proba(X_val_np)
        
        # Grid search for best weights
        best_auc = 0
        best_weights = self.weights.copy()
        
        for ml_w in np.linspace(0.3, 0.7, 5):
            for lstm_w in np.linspace(0.1, 0.4, 4):
                for trans_w in np.linspace(0.1, 0.4, 4):
                    if abs(ml_w + lstm_w + trans_w - 1.0) > 0.01:
                        continue
                    
                    # Weighted average
                    ensemble_proba = ml_w * ml_proba
                    
                    if lstm_proba is not None:
                        # Align lengths (DL models may have different length due to sequence)
                        min_len = min(len(ensemble_proba), len(lstm_proba))
                        ensemble_proba = ensemble_proba[:min_len]
                        ensemble_proba += lstm_w * lstm_proba[:min_len]
                    
                    if transformer_proba is not None:
                        min_len = min(len(ensemble_proba), len(transformer_proba))
                        ensemble_proba = ensemble_proba[:min_len]
                        ensemble_proba += trans_w * transformer_proba[:min_len]
                    
                    # Evaluate
                    y_val_aligned = y_val[:len(ensemble_proba)]
                    auc = roc_auc_score(y_val_aligned, ensemble_proba)
                    
                    if auc > best_auc:
                        best_auc = auc
                        best_weights = {
                            'ml': ml_w,
                            'lstm': lstm_w,
                            'transformer': trans_w,
                            'tcn': 0.0
                        }
        
        self.weights = best_weights
        logger.info(f"Optimized weights: {self.weights}")
        logger.info(f"Validation AUC: {best_auc:.4f}")
        
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict outbreak probabilities using weighted ensemble
        
        Returns:
            Array of probabilities
        """
        # ML prediction
        ml_proba = self.ml_model.predict_proba(X)
        ensemble_proba = self.weights['ml'] * ml_proba
        
        # Convert to numpy for DL models
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        
        # LSTM prediction
        if self.lstm_model and self.weights['lstm'] > 0:
            lstm_proba = self.lstm_model.predict_proba(X_np)
            # Align lengths
            min_len = min(len(ensemble_proba), len(lstm_proba))
            ensemble_proba = ensemble_proba[:min_len]
            ensemble_proba += self.weights['lstm'] * lstm_proba[:min_len]
        
        # Transformer prediction
        if self.transformer_model and self.weights['transformer'] > 0:
            trans_proba = self.transformer_model.predict_proba(X_np)
            # Align lengths
            min_len = min(len(ensemble_proba), len(trans_proba))
            ensemble_proba = ensemble_proba[:min_len]
            ensemble_proba += self.weights['transformer'] * trans_proba[:min_len]
        
        # TCN prediction
        if self.tcn_model and self.weights['tcn'] > 0:
            tcn_proba = self.tcn_model.predict_proba(X_np)
            # Align lengths
            min_len = min(len(ensemble_proba), len(tcn_proba))
            ensemble_proba = ensemble_proba[:min_len]
            ensemble_proba += self.weights['tcn'] * tcn_proba[:min_len]
        
        return ensemble_proba
    
    def predict(self, X: pd.DataFrame, threshold: float = None) -> np.ndarray:
        """
        Predict binary outbreak labels
        
        Args:
            X: Features
            threshold: Decision threshold (uses ML model's optimized threshold if None)
        """
        proba = self.predict_proba(X)
        
        if threshold is None:
            threshold = self.ml_model.threshold
        
        return (proba >= threshold).astype(int)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Evaluate hybrid ensemble"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        y_proba = self.predict_proba(X)
        y_pred = self.predict(X)
        
        # Align lengths
        min_len = min(len(y), len(y_pred))
        y = y[:min_len]
        y_pred = y_pred[:min_len]
        y_proba = y_proba[:min_len]
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_proba),
        }
        
        logger.info("Hybrid Ensemble Evaluation:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def save(self, prefix: str = 'hybrid_'):
        """Save all models"""
        self.ml_model.save(f'{prefix}ml_model.pkl')
        
        if self.lstm_model:
            self.lstm_model.save(f'{prefix}lstm_model.pth')
        
        if self.transformer_model:
            self.transformer_model.save(f'{prefix}transformer_model.pth')
        
        if self.tcn_model:
            self.tcn_model.save(f'{prefix}tcn_model.pth')
        
        # Save weights
        import joblib
        from ..config import ARTIFACTS_DIR
        joblib.dump(self.weights, ARTIFACTS_DIR / f'{prefix}weights.pkl')
        
        logger.info("Hybrid ensemble saved!")
    
    @classmethod
    def load(cls, prefix: str = 'hybrid_'):
        """Load all models"""
        import joblib
        from ..config import ARTIFACTS_DIR
        
        ensemble = cls()
        
        # Load ML model
        ensemble.ml_model = BinaryOutbreakClassifier.load(f'{prefix}ml_model.pkl')
        
        # Load DL models
        try:
            ensemble.lstm_model = DeepLearningClassifier.load(f'{prefix}lstm_model.pth')
            ensemble.use_lstm = True
        except:
            logger.warning("LSTM model not found")
            ensemble.use_lstm = False
        
        try:
            ensemble.transformer_model = DeepLearningClassifier.load(f'{prefix}transformer_model.pth')
            ensemble.use_transformer = True
        except:
            logger.warning("Transformer model not found")
            ensemble.use_transformer = False
        
        try:
            ensemble.tcn_model = DeepLearningClassifier.load(f'{prefix}tcn_model.pth')
            ensemble.use_tcn = True
        except:
            ensemble.use_tcn = False
        
        # Load weights
        try:
            ensemble.weights = joblib.load(ARTIFACTS_DIR / f'{prefix}weights.pkl')
        except:
            logger.warning("Using default weights")
        
        logger.info("Hybrid ensemble loaded!")
        
        return ensemble
