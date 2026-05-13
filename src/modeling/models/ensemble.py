"""
Ensemble Predictor
Combines binary, multiclass, and severity models for complete predictions
"""

import pandas as pd
import numpy as np
import logging

from .binary_classifier import BinaryOutbreakClassifier
from .multiclass_classifier import MulticlassClassifier
from .severity_regressor import SeverityRegressor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnsemblePredictor:
    """
    Combines all three models for complete outbreak predictions
    
    Pipeline:
    1. Binary classifier: Will outbreak occur? (yes/no)
    2. Multiclass classifier: Which disease? (if outbreak)
    3. Severity regressor: How many cases? (if outbreak)
    """
    
    def __init__(
        self,
        binary_model: BinaryOutbreakClassifier = None,
        multiclass_model: MulticlassClassifier = None,
        severity_model: SeverityRegressor = None
    ):
        """
        Args:
            binary_model: Trained binary classifier
            multiclass_model: Trained multiclass classifier
            severity_model: Trained severity regressor
        """
        self.binary_model = binary_model
        self.multiclass_model = multiclass_model
        self.severity_model = severity_model
        
    def predict(self, X: pd.DataFrame, use_regional_thresholds: bool = True) -> pd.DataFrame:
        """
        Make complete predictions
        
        Args:
            X: Features (may include district_id for regional thresholds)
            use_regional_thresholds: Whether to use region-specific risk thresholds (Option 1)
        
        Returns:
            DataFrame with columns:
            - outbreak_probability: Probability of outbreak (0-1)
            - outbreak_prediction: Binary prediction (0/1)
            - predicted_disease: Disease name
            - disease_probability: Probability of predicted disease
            - projected_cases: Expected case count
            - risk_level: High/Medium/Low
        """
        logger.info(f"Making predictions for {len(X)} samples...")
        
        # Extract district_ids if available (for regional thresholds)
        district_ids = None
        X_features = X.copy()
        if 'district_id' in X.columns:
            district_ids = X['district_id'].values
            X_features = X.drop(columns=['district_id'])
        
        # Step 1: Binary prediction
        outbreak_proba = self.binary_model.predict_proba(X_features)
        outbreak_pred = self.binary_model.predict(X_features)
        
        # Step 2: Multiclass prediction
        predicted_diseases, disease_proba = self.multiclass_model.predict_top_disease(X_features)
        
        # Step 3: Severity prediction
        projected_cases = self.severity_model.predict(X_features)
        
        # Set cases to 0 for non-outbreak predictions
        projected_cases = np.where(outbreak_pred == 1, projected_cases, 0)
        
        # Determine risk level (with regional thresholds if available)
        risk_levels = self._assign_risk_levels(
            outbreak_proba, 
            district_ids=district_ids,
            use_regional_thresholds=use_regional_thresholds
        )
        
        # Create results dataframe
        results = pd.DataFrame({
            'outbreak_probability': outbreak_proba,
            'outbreak_prediction': outbreak_pred,
            'predicted_disease': predicted_diseases,
            'disease_probability': disease_proba,
            'projected_cases': projected_cases,
            'risk_level': risk_levels,
        }, index=X.index)
        
        logger.info("Predictions complete!")
        logger.info(f"  Outbreaks predicted: {outbreak_pred.sum()} ({outbreak_pred.sum()/len(X)*100:.1f}%)")
        logger.info(f"  Risk distribution:")
        logger.info(f"    High:   {(risk_levels == 'High').sum()}")
        logger.info(f"    Medium: {(risk_levels == 'Medium').sum()}")
        logger.info(f"    Low:    {(risk_levels == 'Low').sum()}")
        
        return results
    
    def _assign_risk_levels(
        self, 
        probabilities: np.ndarray,
        district_ids: np.ndarray = None,
        use_regional_thresholds: bool = True  # NEW - Option 1
    ) -> np.ndarray:
        """
        Assign risk levels based on outbreak probability using percentiles
        
        Args:
            probabilities: Array of outbreak probabilities
            district_ids: Array of district IDs for regional thresholds (Option 1)
            use_regional_thresholds: Whether to use region-specific thresholds
            
        Returns:
            Array of risk levels ('High', 'Medium', 'Low')
        """
        from ..config import MODEL_CONFIG
        
        # OPTION 1: Region-specific thresholds
        if use_regional_thresholds and district_ids is not None:
            logger.info("Using region-specific risk thresholds (Option 1)...")
            
            # Load district-state mapping
            import pandas as pd
            from pathlib import Path
            districts_df = pd.read_csv(Path(__file__).parent.parent.parent.parent / "data/processed/district_master.csv")
            
            # Calculate historical outbreak rates by state
            model_input = pd.read_csv(Path(__file__).parent.parent.parent.parent / "data/processed/model_input.csv")
            model_input = model_input.merge(districts_df[['district_id', 'state_name']], on='district_id', how='left')
            state_rates = model_input.groupby('state_name')['outbreak_flag'].mean().to_dict()
            
            # Map districts to states
            district_to_state = dict(zip(districts_df['district_id'], districts_df['state_name']))
            
            # Assign risk levels per district based on regional context
            risk_levels = []
            for i, (prob, dist_id) in enumerate(zip(probabilities, district_ids)):
                state = district_to_state.get(dist_id, 'Unknown')
                state_rate = state_rates.get(state, 0.04)  # Default 4% if unknown
                
                # Adjust thresholds based on regional baseline
                # Low-outbreak regions: lower thresholds to catch rare events
                # High-outbreak regions: higher thresholds to avoid false alarms
                if state_rate < 0.03:  # Very low outbreak region (e.g., Rajasthan 2.15%)
                    high_threshold = 0.02  # 2% probability is "high" for these regions
                    medium_threshold = 0.01  # 1% is "medium"
                elif state_rate < 0.05:  # Low outbreak region
                    high_threshold = 0.04
                    medium_threshold = 0.02
                elif state_rate < 0.10:  # Medium outbreak region
                    high_threshold = 0.08
                    medium_threshold = 0.04
                else:  # High outbreak region
                    high_threshold = 0.15
                    medium_threshold = 0.08
                
                if prob >= high_threshold:
                    risk_levels.append('High')
                elif prob >= medium_threshold:
                    risk_levels.append('Medium')
                else:
                    risk_levels.append('Low')
            
            return np.array(risk_levels)
        
        # Original percentile-based thresholds (global)
        if 'high_risk_percentile' in MODEL_CONFIG:
            high_percentile = MODEL_CONFIG['high_risk_percentile']
            medium_percentile = MODEL_CONFIG['medium_risk_percentile']
            
            high_threshold = np.percentile(probabilities, high_percentile)
            medium_threshold = np.percentile(probabilities, medium_percentile)
        else:
            # Fallback to fixed thresholds
            high_threshold = MODEL_CONFIG.get('high_risk_threshold', 0.60)
            medium_threshold = MODEL_CONFIG.get('medium_risk_threshold', 0.30)
        
        risk_levels = np.where(
            probabilities >= high_threshold,
            'High',
            np.where(
                probabilities >= medium_threshold,
                'Medium',
                'Low'
            )
        )
        
        return risk_levels
    
    def predict_with_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions and include input features
        
        Returns:
            DataFrame with predictions + original features
        """
        predictions = self.predict(X)
        
        # Combine with original features
        result = pd.concat([X.reset_index(drop=True), predictions.reset_index(drop=True)], axis=1)
        
        return result
    
    def evaluate(
        self,
        X: pd.DataFrame,
        y_binary: pd.Series,
        y_multiclass: pd.Series,
        y_severity: pd.Series
    ) -> dict:
        """
        Evaluate all models
        
        Args:
            X: Features
            y_binary: True outbreak flags (0/1)
            y_multiclass: True disease names
            y_severity: True case counts
            
        Returns:
            Dictionary with all metrics
        """
        logger.info("="*60)
        logger.info("Ensemble Evaluation")
        logger.info("="*60)
        
        # Evaluate each model
        binary_metrics = self.binary_model.evaluate(X, y_binary)
        multiclass_metrics = self.multiclass_model.evaluate(X, y_multiclass)
        
        # Evaluate severity only on outbreak samples
        outbreak_mask = y_binary == 1
        severity_metrics = self.severity_model.evaluate(X, y_severity, outbreak_mask)
        
        metrics = {
            'binary': binary_metrics,
            'multiclass': multiclass_metrics,
            'severity': severity_metrics,
        }
        
        return metrics
    
    def save_all(self, prefix: str = ''):
        """Save all models"""
        logger.info("Saving all models...")
        
        self.binary_model.save(f'{prefix}binary_classifier.pkl')
        self.multiclass_model.save(f'{prefix}multiclass_classifier.pkl')
        self.severity_model.save(f'{prefix}severity_regressor.pkl')
        
        logger.info("All models saved!")
    
    @staticmethod
    def load_all(prefix: str = ''):
        """Load all models"""
        logger.info("Loading all models...")
        
        binary_model = BinaryOutbreakClassifier.load(f'{prefix}binary_classifier.pkl')
        multiclass_model = MulticlassClassifier.load(f'{prefix}multiclass_classifier.pkl')
        severity_model = SeverityRegressor.load(f'{prefix}severity_regressor.pkl')
        
        ensemble = EnsemblePredictor(binary_model, multiclass_model, severity_model)
        
        logger.info("All models loaded!")
        
        return ensemble
    
    def get_feature_importance(self) -> dict:
        """
        Get feature importance from all models
        
        Returns:
            Dictionary with importance dataframes for each model
        """
        importance = {}
        
        if self.binary_model.feature_importance_ is not None:
            importance['binary'] = self.binary_model.feature_importance_
        
        if self.multiclass_model.feature_importance_ is not None:
            importance['multiclass'] = self.multiclass_model.feature_importance_
        
        if self.severity_model.feature_importance_ is not None:
            importance['severity'] = self.severity_model.feature_importance_
        
        return importance
