"""
Hybrid ML+DL Training Script
Train ensemble combining XGBoost/LightGBM with LSTM/Transformer
"""

import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.modeling.config import MODEL_CONFIG, PROCESSED_DIR
from src.modeling.features import FeatureEngineer, prepare_training_data
from src.modeling.models import HybridMLDLEnsemble

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_hybrid_model():
    """
    Train hybrid ML+DL ensemble for maximum accuracy
    """
    logger.info("="*80)
    logger.info("cHeal Hybrid ML+DL Training Pipeline")
    logger.info("Combining XGBoost/LightGBM with LSTM/Transformer")
    logger.info("="*80)
    
    # ========================================================================
    # STEP 1: Load Data
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 1: Loading Data")
    logger.info("="*80)
    
    # Load binary data
    df_binary = pd.read_csv(PROCESSED_DIR / 'model_input.csv')
    logger.info(f"Loaded binary data: {df_binary.shape}")
    
    # Check for missing features
    engineer = FeatureEngineer()
    is_valid, missing = engineer.validate_features(df_binary)
    
    if not is_valid:
        logger.warning(f"Missing {len(missing)} features: {missing}")
        logger.info("Adding missing features with default values...")
        for feat in missing:
            df_binary[feat] = 0.0
        logger.info("Created dummy features")
    
    # ========================================================================
    # STEP 2: Prepare Training Data
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 2: Preparing Training Data")
    logger.info("="*80)
    
    # Binary data (preserve district_id for stratified SMOTE)
    X_train, X_test, y_train, y_test = prepare_training_data(
        df_binary,
        df_binary['outbreak_flag'],
        test_size=MODEL_CONFIG['test_size'],
        stratify=True,
        random_state=MODEL_CONFIG['random_state'],
        preserve_district_id=True
    )
    
    logger.info(f"Training set: {X_train.shape}")
    logger.info(f"Test set: {X_test.shape}")
    logger.info(f"Class distribution: {y_train.value_counts().to_dict()}")
    
    # ========================================================================
    # STEP 3: Train Hybrid Ensemble
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 3: Training Hybrid ML+DL Ensemble")
    logger.info("="*80)
    
    # Initialize hybrid ensemble
    hybrid_model = HybridMLDLEnsemble(
        use_lstm=True,  # Include LSTM
        use_transformer=True,  # Include Transformer
        use_tcn=False  # Skip TCN for speed (optional)
    )
    
    # Train all models
    hybrid_model.train(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        apply_smote=True,
        calibrate=True,
        dl_epochs=50  # Reduce epochs for faster training (increase to 100-150 for best results)
    )
    
    # ========================================================================
    # STEP 4: Evaluate Hybrid Ensemble
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 4: Evaluating Hybrid Ensemble")
    logger.info("="*80)
    
    metrics = hybrid_model.evaluate(X_test, y_test)
    
    logger.info("\n" + "="*80)
    logger.info("HYBRID ENSEMBLE RESULTS")
    logger.info("="*80)
    logger.info(f"Accuracy:  {metrics['accuracy']*100:.2f}%")
    logger.info(f"Precision: {metrics['precision']*100:.2f}%")
    logger.info(f"Recall:    {metrics['recall']*100:.2f}%")
    logger.info(f"F1 Score:  {metrics['f1']*100:.2f}%")
    logger.info(f"ROC-AUC:   {metrics['roc_auc']*100:.2f}%")
    logger.info("="*80)
    
    # ========================================================================
    # STEP 5: Save Models
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 5: Saving Models")
    logger.info("="*80)
    
    hybrid_model.save(prefix='hybrid_')
    
    logger.info("\n" + "="*80)
    logger.info("✅ HYBRID TRAINING COMPLETE")
    logger.info("="*80)
    logger.info("\nNext steps:")
    logger.info("1. Use hybrid model for predictions: python src/modeling/predict_hybrid.py")
    logger.info("2. Compare with ML-only model performance")
    logger.info("\nExpected improvements:")
    logger.info("- Better temporal pattern recognition (LSTM)")
    logger.info("- Long-range dependency capture (Transformer)")
    logger.info("- Improved accuracy through ensemble diversity")
    
    return hybrid_model, metrics


if __name__ == "__main__":
    try:
        # Check for PyTorch
        try:
            import torch
            logger.info(f"PyTorch version: {torch.__version__}")
            logger.info(f"CUDA available: {torch.cuda.is_available()}")
        except ImportError:
            logger.error("PyTorch not installed!")
            logger.error("Install with: pip install torch torchvision torchaudio")
            sys.exit(1)
        
        # Train hybrid model
        model, metrics = train_hybrid_model()
        
        # Print summary
        print("\n" + "="*80)
        print("TRAINING SUMMARY")
        print("="*80)
        print(f"✅ Hybrid ML+DL ensemble trained successfully")
        print(f"📊 Final Accuracy: {metrics['accuracy']*100:.2f}%")
        print(f"📊 Final ROC-AUC: {metrics['roc_auc']*100:.2f}%")
        print("="*80)
        
    except Exception as e:
        logger.exception("Training failed!")
        sys.exit(1)
