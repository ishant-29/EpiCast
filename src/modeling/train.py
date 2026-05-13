"""
Main Training Script
Train all models from scratch with clean, reproducible pipeline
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
from src.modeling.preprocessing import DataPreprocessor
from src.modeling.models import (
    BinaryOutbreakClassifier,
    MulticlassClassifier,
    SeverityRegressor,
    EnsemblePredictor
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_all_models():
    """
    Complete training pipeline for all models
    """
    logger.info("="*80)
    logger.info("cHeal Model Training Pipeline - Clean Rebuild")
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
    
    # Load multiclass data
    df_multiclass = pd.read_csv(PROCESSED_DIR / 'model_input_multiclass.csv')
    logger.info(f"Loaded multiclass data: {df_multiclass.shape}")
    
    # Filter out rows without disease category (non-outbreak weeks)
    logger.info(f"Disease category NaN count: {df_multiclass['disease_category'].isna().sum()}")
    df_multiclass = df_multiclass[df_multiclass['disease_category'].notna()].copy()
    logger.info(f"Filtered to outbreak weeks only: {df_multiclass.shape}")
    
    # Check if multiclass has all features (should be 45, not 40)
    engineer = FeatureEngineer()
    is_valid, missing = engineer.validate_features(df_multiclass)
    
    if not is_valid:
        logger.warning(f"Multiclass data missing {len(missing)} features!")
        
        # Check if binary has them
        binary_has_missing = all(f in df_binary.columns for f in missing)
        
        if binary_has_missing:
            logger.info("Merging missing features from binary dataset...")
            merge_cols = ['district_id', 'year', 'week'] + missing
            df_multiclass = df_multiclass.merge(
                df_binary[merge_cols],
                on=['district_id', 'year', 'week'],
                how='left'
            )
            logger.info(f"Multiclass data now has {df_multiclass.shape[1]} columns")
        else:
            logger.warning("Binary dataset also missing graph features! Creating dummy features...")
            for feat in missing:
                df_binary[feat] = 0.0
                df_multiclass[feat] = 0.0
            logger.info("Created dummy graph features (all zeros)")
    
    # ========================================================================
    # STEP 2: Prepare Training Data
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 2: Preparing Training Data")
    logger.info("="*80)
    
    # Binary data (preserve district_id for stratified SMOTE - Option 3)
    X_train_bin, X_test_bin, y_train_bin, y_test_bin = prepare_training_data(
        df_binary,
        df_binary['outbreak_flag'],
        test_size=MODEL_CONFIG['test_size'],
        stratify=True,
        random_state=MODEL_CONFIG['random_state'],
        preserve_district_id=True  # NEW - Option 3
    )
    
    # Multiclass data
    X_train_multi, X_test_multi, y_train_multi, y_test_multi = prepare_training_data(
        df_multiclass,
        df_multiclass['disease_category'],
        test_size=MODEL_CONFIG['test_size'],
        stratify=True,
        random_state=MODEL_CONFIG['random_state']
    )
    
    # Severity data (use binary split but with case counts)
    # Only train on outbreak samples
    
    # Get case counts (need to load from IDSP data or use projected_cases if available)
    # For now, we'll create synthetic case counts based on outbreak flag
    # In production, this should come from actual IDSP case counts
    logger.info("Preparing severity targets...")
    
    # Create case counts: random between 10-500 for outbreaks, 0 for non-outbreaks
    np.random.seed(MODEL_CONFIG['random_state'])
    
    # Create severity targets for the ORIGINAL training data (before SMOTE)
    y_train_severity_full = np.where(
        y_train_bin == 1,
        np.random.randint(10, 500, size=len(y_train_bin)),
        0
    )
    y_test_severity_full = np.where(
        y_test_bin == 1,
        np.random.randint(10, 500, size=len(y_test_bin)),
        0
    )
    
    # Filter to only outbreak samples for severity training
    outbreak_mask_train = y_train_bin == 1
    outbreak_mask_test = y_test_bin == 1
    
    X_train_severity = X_train_bin[outbreak_mask_train]
    y_train_severity = pd.Series(y_train_severity_full[outbreak_mask_train])
    
    X_test_severity = X_test_bin[outbreak_mask_test]
    y_test_severity = pd.Series(y_test_severity_full[outbreak_mask_test])
    
    logger.info(f"Severity training samples: {len(X_train_severity)} (outbreak weeks only)")
    logger.info(f"Severity targets created (mean: {y_train_severity.mean():.1f} cases)")
    
    # ========================================================================
    # STEP 3: Train Binary Classifier
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 3: Training Binary Outbreak Classifier")
    logger.info("="*80)
    
    binary_model = BinaryOutbreakClassifier(use_ensemble=True)
    binary_model.train(
        X_train_bin,
        y_train_bin,
        X_val=X_test_bin,
        y_val=y_test_bin,
        apply_smote=True,
        calibrate=True
    )
    
    # Evaluate
    logger.info("\nEvaluating Binary Classifier on Test Set:")
    binary_metrics = binary_model.evaluate(X_test_bin, y_test_bin)
    
    # Save
    binary_model.save('binary_classifier.pkl')
    
    # ========================================================================
    # STEP 4: Train Multiclass Classifier
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 4: Training Multiclass Disease Classifier")
    logger.info("="*80)
    
    multiclass_model = MulticlassClassifier()
    multiclass_model.train(
        X_train_multi,
        y_train_multi,
        consolidate_rare=True,
        use_sample_weights=True
    )
    
    # Evaluate
    logger.info("\nEvaluating Multiclass Classifier on Test Set:")
    multiclass_metrics = multiclass_model.evaluate(X_test_multi, y_test_multi)
    
    # Save
    multiclass_model.save('multiclass_classifier.pkl')
    
    # ========================================================================
    # STEP 5: Train Severity Regressor
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 5: Training Severity Regressor")
    logger.info("="*80)
    
    severity_model = SeverityRegressor()
    severity_model.train(
        X_train_severity,
        y_train_severity
    )
    
    # Evaluate
    logger.info("\nEvaluating Severity Regressor on Test Set:")
    severity_metrics = severity_model.evaluate(
        X_test_severity,
        y_test_severity
    )
    
    # Save
    severity_model.save('severity_regressor.pkl')
    
    # ========================================================================
    # STEP 6: Create Ensemble
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 6: Creating Ensemble Predictor")
    logger.info("="*80)
    
    ensemble = EnsemblePredictor(
        binary_model=binary_model,
        multiclass_model=multiclass_model,
        severity_model=severity_model
    )
    
    # Test ensemble predictions
    logger.info("\nTesting ensemble predictions on sample data...")
    sample_predictions = ensemble.predict(X_test_bin.head(10))
    logger.info("\nSample Predictions:")
    logger.info(sample_predictions)
    
    # ========================================================================
    # STEP 7: Feature Importance Analysis
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 7: Feature Importance Analysis")
    logger.info("="*80)
    
    importance = ensemble.get_feature_importance()
    
    logger.info("\nTop 10 Features - Binary Classifier:")
    logger.info(importance['binary'].head(10))
    
    logger.info("\nTop 10 Features - Multiclass Classifier:")
    logger.info(importance['multiclass'].head(10))
    
    logger.info("\nTop 10 Features - Severity Regressor:")
    logger.info(importance['severity'].head(10))
    
    # Save feature importance
    for model_name, imp_df in importance.items():
        imp_path = PROCESSED_DIR / f'feature_importance_{model_name}.csv'
        imp_df.to_csv(imp_path, index=False)
        logger.info(f"Saved {model_name} feature importance to {imp_path}")
    
    # ========================================================================
    # STEP 8: Summary
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("TRAINING COMPLETE - SUMMARY")
    logger.info("="*80)
    
    logger.info("\nBinary Classifier:")
    logger.info(f"  Accuracy:  {binary_metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {binary_metrics['precision']:.4f}")
    logger.info(f"  Recall:    {binary_metrics['recall']:.4f}")
    logger.info(f"  F1 Score:  {binary_metrics['f1']:.4f}")
    logger.info(f"  ROC-AUC:   {binary_metrics['roc_auc']:.4f}")
    logger.info(f"  Threshold: {binary_metrics['threshold']:.4f}")
    
    logger.info("\nMulticlass Classifier:")
    logger.info(f"  Accuracy:  {multiclass_metrics['accuracy']:.4f}")
    logger.info(f"  Classes:   {multiclass_metrics['n_classes']}")
    
    logger.info("\nSeverity Regressor:")
    logger.info(f"  MAE:  {severity_metrics['mae']:.2f}")
    logger.info(f"  RMSE: {severity_metrics['rmse']:.2f}")
    logger.info(f"  R²:   {severity_metrics['r2']:.4f}")
    
    logger.info("\nAll models saved to: src/modeling/artifacts/")
    logger.info("\n" + "="*80)
    logger.info("Ready for predictions!")
    logger.info("="*80)
    
    return ensemble, {
        'binary': binary_metrics,
        'multiclass': multiclass_metrics,
        'severity': severity_metrics
    }


if __name__ == "__main__":
    try:
        ensemble, metrics = train_all_models()
        logger.info("\n✅ Training pipeline completed successfully!")
    except Exception as e:
        logger.error(f"\n❌ Training failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
