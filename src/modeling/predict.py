"""
Prediction Script
Generate predictions for future time periods
"""

import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.modeling.config import PROCESSED_DIR
from src.modeling.features import FeatureEngineer
from src.modeling.models import EnsemblePredictor
from src.config import cfg

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_predictions(year: int = None):
    """
    Generate predictions for specified year
    
    Args:
        year: Target year for predictions (default: from config)
    """
    if year is None:
        year = cfg.TARGET_FORECAST_YEAR
    
    logger.info("="*80)
    logger.info(f"Generating Predictions for {year}")
    logger.info("="*80)
    
    # ========================================================================
    # STEP 1: Load Future Panel
    # ========================================================================
    logger.info("\nSTEP 1: Loading Future Panel Data")
    
    future_panel_path = PROCESSED_DIR / f'future_panel_{year}.csv'
    
    if not future_panel_path.exists():
        logger.error(f"Future panel not found: {future_panel_path}")
        logger.error(f"Please run data engineering pipeline first:")
        logger.error(f"  python src/data_engineering/08_generate_future_panel.py")
        sys.exit(1)
    
    df_future = pd.read_csv(future_panel_path)
    logger.info(f"Loaded future panel: {df_future.shape}")
    logger.info(f"  Districts: {df_future['district_id'].nunique()}")
    logger.info(f"  Weeks: {df_future['week'].min()} to {df_future['week'].max()}")
    
    # ========================================================================
    # STEP 2: Validate and Fix Features
    # ========================================================================
    logger.info("\nSTEP 2: Validating Features")
    
    engineer = FeatureEngineer()
    is_valid, missing = engineer.validate_features(df_future)
    
    if not is_valid:
        logger.warning(f"Missing {len(missing)} required features: {missing}")
        logger.info("Adding missing features with default values...")
        
        # Add missing features with reasonable defaults
        for feat in missing:
            if feat in ['outbreak_count_8w', 'outbreak_any_4w', 'outbreak_any_8w', 'neighbor_outbreak_count_4w']:
                # Temporal outbreak features - use 0 for future (no outbreaks yet)
                df_future[feat] = 0
            elif feat in ['graph_eigenvector', 'graph_pagerank', 'graph_closeness', 'graph_clustering', 'graph_degree']:
                # Graph features - use 0 (dummy values)
                df_future[feat] = 0.0
            elif feat == 'rain_x_humidity':
                # Interaction feature
                df_future[feat] = df_future['rain_weekly'] * df_future['humidity_weekly']
            elif feat == 'is_monsoon':
                # Monsoon indicator (weeks 24-36 roughly)
                df_future[feat] = ((df_future['week'] >= 24) & (df_future['week'] <= 36)).astype(int)
            else:
                # Default to 0
                df_future[feat] = 0.0
        
        logger.info(f"Added {len(missing)} missing features")
    
    logger.info("✓ All required features present")
    
    # Extract features (preserve district_id for regional thresholds - Option 1)
    X_future = engineer.get_features(df_future, fill_missing=True)
    X_future['district_id'] = df_future['district_id'].values  # Add district_id for regional thresholds
    logger.info(f"Feature matrix: {X_future.shape}")
    
    # ========================================================================
    # STEP 3: Load Models
    # ========================================================================
    logger.info("\nSTEP 3: Loading Trained Models")
    
    try:
        ensemble = EnsemblePredictor.load_all()
    except Exception as e:
        logger.error(f"Failed to load models: {str(e)}")
        logger.error("Please train models first:")
        logger.error("  python src/modeling/train.py")
        sys.exit(1)
    
    logger.info("✓ All models loaded successfully")
    
    # ========================================================================
    # STEP 4: Generate Predictions
    # ========================================================================
    logger.info("\nSTEP 4: Generating Predictions")
    
    predictions = ensemble.predict(X_future)
    
    # Add metadata
    predictions['district_id'] = df_future['district_id'].values
    predictions['year'] = year
    predictions['week'] = df_future['week'].values
    
    # Reorder columns
    cols = ['district_id', 'year', 'week', 'outbreak_probability', 'outbreak_prediction',
            'predicted_disease', 'disease_probability', 'projected_cases', 'risk_level']
    predictions = predictions[cols]
    
    logger.info(f"\nPrediction Summary:")
    logger.info(f"  Total predictions: {len(predictions):,}")
    logger.info(f"  Predicted outbreaks: {predictions['outbreak_prediction'].sum():,} ({predictions['outbreak_prediction'].mean()*100:.1f}%)")
    logger.info(f"  Total projected cases: {predictions['projected_cases'].sum():,}")
    logger.info(f"\n  Risk Distribution:")
    logger.info(f"    High:   {(predictions['risk_level'] == 'High').sum():,} ({(predictions['risk_level'] == 'High').mean()*100:.1f}%)")
    logger.info(f"    Medium: {(predictions['risk_level'] == 'Medium').sum():,} ({(predictions['risk_level'] == 'Medium').mean()*100:.1f}%)")
    logger.info(f"    Low:    {(predictions['risk_level'] == 'Low').sum():,} ({(predictions['risk_level'] == 'Low').mean()*100:.1f}%)")
    
    logger.info(f"\n  Top 5 Predicted Diseases:")
    top_diseases = predictions['predicted_disease'].value_counts().head(5)
    for disease, count in top_diseases.items():
        logger.info(f"    {disease}: {count:,}")
    
    # ========================================================================
    # STEP 5: Save Predictions
    # ========================================================================
    logger.info("\nSTEP 5: Saving Predictions")
    
    output_path = PROCESSED_DIR / f'predictions_{year}.csv'
    predictions.to_csv(output_path, index=False)
    logger.info(f"✓ Saved predictions to: {output_path}")
    
    # Also save high-risk districts for quick reference
    high_risk = predictions[predictions['risk_level'] == 'High'].copy()
    high_risk = high_risk.sort_values('outbreak_probability', ascending=False)
    
    high_risk_path = PROCESSED_DIR / f'predictions_{year}_high_risk.csv'
    high_risk.to_csv(high_risk_path, index=False)
    logger.info(f"✓ Saved high-risk predictions to: {high_risk_path}")
    
    # ========================================================================
    # STEP 6: Generate Summary Statistics
    # ========================================================================
    logger.info("\nSTEP 6: Generating Summary Statistics")
    
    # By week
    weekly_summary = predictions.groupby('week').agg({
        'outbreak_prediction': 'sum',
        'outbreak_probability': 'mean',
        'projected_cases': 'sum'
    }).round(2)
    weekly_summary.columns = ['predicted_outbreaks', 'mean_probability', 'total_cases']
    
    summary_path = PROCESSED_DIR / f'predictions_{year}_weekly_summary.csv'
    weekly_summary.to_csv(summary_path)
    logger.info(f"✓ Saved weekly summary to: {summary_path}")
    
    # By risk level and disease
    risk_disease_summary = predictions.groupby(['risk_level', 'predicted_disease']).size().reset_index(name='count')
    risk_disease_summary = risk_disease_summary.sort_values(['risk_level', 'count'], ascending=[False, False])
    
    risk_disease_path = PROCESSED_DIR / f'predictions_{year}_risk_disease_summary.csv'
    risk_disease_summary.to_csv(risk_disease_path, index=False)
    logger.info(f"✓ Saved risk-disease summary to: {risk_disease_path}")
    
    logger.info("\n" + "="*80)
    logger.info("PREDICTION COMPLETE")
    logger.info("="*80)
    logger.info(f"\nOutput files:")
    logger.info(f"  1. {output_path}")
    logger.info(f"  2. {high_risk_path}")
    logger.info(f"  3. {summary_path}")
    logger.info(f"  4. {risk_disease_path}")
    logger.info("\nReady for visualization!")
    
    return predictions


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate outbreak predictions')
    parser.add_argument('--year', type=int, default=None, help='Target year for predictions')
    args = parser.parse_args()
    
    try:
        predictions = generate_predictions(year=args.year)
        logger.info("\n✅ Prediction pipeline completed successfully!")
    except Exception as e:
        logger.error(f"\n❌ Prediction failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
