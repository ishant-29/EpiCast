"""
Data Preprocessing
Handles SMOTE, scaling, and data transformations
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
import logging
import joblib

from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.calibration import CalibratedClassifierCV

from .config import MODEL_CONFIG, ARTIFACTS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles all preprocessing operations"""
    
    def __init__(self):
        self.scaler = None
        self.label_encoder = None
        
    def apply_smote(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        strategy: float = 0.40,
        use_tomek: bool = True,
        max_majority_samples: int = None,  # REMOVED LIMIT - USE ALL DATA
        stratify_by_region: bool = False,  # NEW - Option 3
        region_column: str = None,  # NEW - Option 3
        stratify_by_disease: bool = False,  # NEW - For multiclass fairness
        disease_column: str = None  # NEW - For multiclass fairness
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply SMOTE or SMOTE-Tomek to handle class imbalance
        
        Args:
            X: Features
            y: Target
            strategy: Minority class ratio (0.4 = 40% of majority)
            use_tomek: Whether to use Tomek links for cleaning
            max_majority_samples: Max samples from majority class (for speed)
            stratify_by_region: Whether to apply SMOTE separately per region (Option 3)
            region_column: Column name for region stratification
            stratify_by_disease: Whether to ensure fair disease representation
            disease_column: Column name for disease stratification
            
        Returns:
            X_resampled, y_resampled
        """
        logger.info(f"Original class distribution:\n{y.value_counts()}")
        logger.info(f"Original shape: {X.shape}")
        
        # NEW: Stratified SMOTE by state AND disease for maximum fairness
        if stratify_by_region and stratify_by_disease and region_column and disease_column:
            logger.info(f"Applying stratified SMOTE by {region_column} AND {disease_column}...")
            
            X_resampled_list = []
            y_resampled_list = []
            
            # Reset indices
            X = X.reset_index(drop=True)
            y = y.reset_index(drop=True)
            
            # Get unique combinations of state and disease
            if disease_column in X.columns:
                state_disease_combos = X[[region_column, disease_column]].drop_duplicates()
                
                for _, row in state_disease_combos.iterrows():
                    state = row[region_column]
                    disease = row[disease_column]
                    
                    # Get samples for this state-disease combination
                    combo_mask = (X[region_column] == state) & (X[disease_column] == disease)
                    X_combo = X[combo_mask].drop(columns=[region_column, disease_column])
                    y_combo = y[combo_mask]
                    
                    # Skip if too few samples
                    if len(y_combo) < 10 or y_combo.nunique() < 2:
                        X_resampled_list.append(X_combo)
                        y_resampled_list.append(y_combo)
                        continue
                    
                    # Apply SMOTE
                    try:
                        min_class_count = y_combo.value_counts().min()
                        k_neighbors = min(5, min_class_count - 1)
                        sampler = SMOTE(
                            sampling_strategy=strategy,
                            random_state=MODEL_CONFIG['random_state'],
                            k_neighbors=k_neighbors
                        )
                        X_combo_resampled, y_combo_resampled = sampler.fit_resample(X_combo, y_combo)
                        
                        logger.info(f"  {state} + {disease}: {len(y_combo)} -> {len(y_combo_resampled)} samples")
                        
                        X_resampled_list.append(pd.DataFrame(X_combo_resampled, columns=X_combo.columns))
                        y_resampled_list.append(pd.Series(y_combo_resampled))
                    except Exception as e:
                        logger.warning(f"  {state} + {disease}: SMOTE failed, using original")
                        X_resampled_list.append(X_combo)
                        y_resampled_list.append(y_combo)
                
                # Combine all combinations
                X_resampled = pd.concat(X_resampled_list, ignore_index=True)
                y_resampled = pd.concat(y_resampled_list, ignore_index=True)
                
                logger.info(f"Stratified SMOTE by state+disease complete")
                logger.info(f"Resampled class distribution:\n{y_resampled.value_counts()}")
                logger.info(f"Resampled shape: {X_resampled.shape}")
                
                return X_resampled, y_resampled.values
        
        # OPTION 3: Stratified SMOTE by region only
        if stratify_by_region and region_column and region_column in X.columns:
            logger.info(f"Applying stratified SMOTE by {region_column}...")
            
            X_resampled_list = []
            y_resampled_list = []
            
            # Reset indices to avoid alignment issues
            X = X.reset_index(drop=True)
            y = y.reset_index(drop=True)
            
            regions = X[region_column].unique()
            for region in regions:
                region_mask = X[region_column] == region
                X_region = X[region_mask].drop(columns=[region_column])
                y_region = y[region_mask]
                
                # Skip if too few samples or only one class
                if len(y_region) < 10 or y_region.nunique() < 2:
                    logger.info(f"  Region {region}: Skipping (too few samples or single class)")
                    X_resampled_list.append(X_region)
                    y_resampled_list.append(y_region)
                    continue
                
                # Check if minority class has enough samples for SMOTE
                min_class_count = y_region.value_counts().min()
                if min_class_count < 2:
                    logger.info(f"  Region {region}: Skipping SMOTE (minority class < 2 samples)")
                    X_resampled_list.append(X_region)
                    y_resampled_list.append(y_region)
                    continue
                
                # Apply SMOTE to this region
                try:
                    k_neighbors = min(5, min_class_count - 1)
                    sampler = SMOTE(
                        sampling_strategy=strategy,
                        random_state=MODEL_CONFIG['random_state'],
                        k_neighbors=k_neighbors
                        # Removed n_jobs parameter - not supported in this version
                    )
                    X_region_resampled, y_region_resampled = sampler.fit_resample(X_region, y_region)
                    
                    logger.info(f"  Region {region}: {len(y_region)} -> {len(y_region_resampled)} samples")
                    
                    X_resampled_list.append(pd.DataFrame(X_region_resampled, columns=X_region.columns))
                    y_resampled_list.append(pd.Series(y_region_resampled))
                except Exception as e:
                    logger.warning(f"  Region {region}: SMOTE failed ({e}), using original data")
                    X_resampled_list.append(X_region)
                    y_resampled_list.append(y_region)
            
            # Combine all regions
            X_resampled = pd.concat(X_resampled_list, ignore_index=True)
            y_resampled = pd.concat(y_resampled_list, ignore_index=True)
            
            logger.info(f"Stratified SMOTE complete")
            logger.info(f"Resampled class distribution:\n{y_resampled.value_counts()}")
            logger.info(f"Resampled shape: {X_resampled.shape}")
            
            return X_resampled, y_resampled.values
        
        # Original SMOTE logic (non-stratified)
        # Speed optimization: subsample majority class if too large
        if max_majority_samples is not None:
            majority_class = y.value_counts().idxmax()
            minority_class = y.value_counts().idxmin()
            
            majority_mask = y == majority_class
            minority_mask = y == minority_class
            
            n_majority = majority_mask.sum()
            n_minority = minority_mask.sum()
            
            if n_majority > max_majority_samples:
                logger.info(f"Subsampling majority class from {n_majority} to {max_majority_samples} for speed...")
                
                # Keep all minority samples
                X_minority = X[minority_mask]
                y_minority = y[minority_mask]
                
                # Subsample majority
                X_majority = X[majority_mask].sample(n=max_majority_samples, random_state=MODEL_CONFIG['random_state'])
                y_majority = y[majority_mask].loc[X_majority.index]
                
                # Combine
                X = pd.concat([X_minority, X_majority])
                y = pd.concat([y_minority, y_majority])
                
                logger.info(f"After subsampling: {X.shape}")
                logger.info(f"Class distribution:\n{y.value_counts()}")
        
        if use_tomek:
            sampler = SMOTETomek(
                sampling_strategy=strategy,
                random_state=MODEL_CONFIG['random_state']
                # Removed n_jobs parameter
            )
        else:
            sampler = SMOTE(
                sampling_strategy=strategy,
                random_state=MODEL_CONFIG['random_state'],
                k_neighbors=MODEL_CONFIG['smote_k_neighbors']
                # Removed n_jobs parameter
            )
        
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        logger.info(f"Resampled class distribution:\n{pd.Series(y_resampled).value_counts()}")
        logger.info(f"Resampled shape: {X_resampled.shape}")
        
        # Convert back to DataFrame with original column names
        if isinstance(X, pd.DataFrame):
            X_resampled = pd.DataFrame(X_resampled, columns=X.columns)
        
        return X_resampled, y_resampled
    
    def scale_features(
        self,
        X_train: pd.DataFrame,
        X_test: Optional[pd.DataFrame] = None,
        save_scaler: bool = True
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Scale features using StandardScaler
        
        Args:
            X_train: Training features
            X_test: Test features (optional)
            save_scaler: Whether to save the scaler
            
        Returns:
            X_train_scaled, X_test_scaled (if provided)
        """
        self.scaler = StandardScaler()
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        
        X_test_scaled = None
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
        if save_scaler:
            scaler_path = ARTIFACTS_DIR / 'feature_scaler.pkl'
            joblib.dump(self.scaler, scaler_path)
            logger.info(f"Saved scaler to {scaler_path}")
        
        return X_train_scaled, X_test_scaled
    
    def encode_labels(
        self,
        y_train: pd.Series,
        y_test: Optional[pd.Series] = None,
        save_encoder: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
        """
        Encode categorical labels to integers
        
        Returns:
            y_train_encoded, y_test_encoded, label_mapping
        """
        self.label_encoder = LabelEncoder()
        
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        
        y_test_encoded = None
        if y_test is not None:
            y_test_encoded = self.label_encoder.transform(y_test)
        
        # Create mapping dictionary
        label_mapping = {
            i: label for i, label in enumerate(self.label_encoder.classes_)
        }
        
        if save_encoder:
            encoder_path = ARTIFACTS_DIR / 'label_encoder.pkl'
            mapping_path = ARTIFACTS_DIR / 'label_mapping.json'
            
            joblib.dump(self.label_encoder, encoder_path)
            
            import json
            with open(mapping_path, 'w') as f:
                json.dump(label_mapping, f, indent=2)
            
            logger.info(f"Saved encoder to {encoder_path}")
            logger.info(f"Saved mapping to {mapping_path}")
        
        return y_train_encoded, y_test_encoded, label_mapping
    
    def consolidate_rare_classes(
        self,
        y: pd.Series,
        min_samples: int = 100,
        rare_class_name: str = 'Other'
    ) -> pd.Series:
        """
        Consolidate rare classes into a single 'Other' category
        
        Args:
            y: Target series
            min_samples: Minimum samples to keep class separate
            rare_class_name: Name for consolidated rare classes
            
        Returns:
            Consolidated target series
        """
        value_counts = y.value_counts()
        rare_classes = value_counts[value_counts < min_samples].index.tolist()
        
        if rare_classes:
            logger.info(f"Consolidating {len(rare_classes)} rare classes: {rare_classes}")
            y_consolidated = y.copy()
            y_consolidated = y_consolidated.replace(rare_classes, rare_class_name)
            logger.info(f"New class distribution:\n{y_consolidated.value_counts()}")
            return y_consolidated
        else:
            logger.info("No rare classes to consolidate")
            return y
    
    @staticmethod
    def calibrate_classifier(
        model,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        method: str = 'isotonic',
        cv: int = 5
    ):
        """
        Calibrate classifier probabilities
        
        Args:
            model: Trained classifier
            X_train: Training features
            y_train: Training target
            method: 'isotonic' or 'sigmoid'
            cv: Number of cross-validation folds
            
        Returns:
            Calibrated classifier
        """
        logger.info(f"Calibrating classifier using {method} method...")
        
        calibrated = CalibratedClassifierCV(
            model,
            method=method,
            cv=cv,
            n_jobs=-1
        )
        
        calibrated.fit(X_train, y_train)
        
        logger.info("Calibration complete")
        return calibrated
    
    @staticmethod
    def compute_sample_weights(y: pd.Series, method: str = 'balanced') -> np.ndarray:
        """
        Compute sample weights for imbalanced data
        
        Args:
            y: Target series
            method: 'balanced' or 'sqrt'
            
        Returns:
            Sample weights array
        """
        from sklearn.utils.class_weight import compute_sample_weight
        
        if method == 'balanced':
            weights = compute_sample_weight('balanced', y)
        elif method == 'sqrt':
            # Square root of inverse frequency
            value_counts = y.value_counts()
            class_weights = np.sqrt(len(y) / value_counts)
            weights = y.map(class_weights).values
        else:
            raise ValueError(f"Unknown method: {method}")
        
        logger.info(f"Computed sample weights using {method} method")
        logger.info(f"Weight range: {weights.min():.2f} to {weights.max():.2f}")
        
        return weights


def load_preprocessor(scaler_path: str = None, encoder_path: str = None) -> DataPreprocessor:
    """
    Load saved preprocessor with scaler and encoder
    
    Returns:
        DataPreprocessor instance
    """
    preprocessor = DataPreprocessor()
    
    if scaler_path is None:
        scaler_path = ARTIFACTS_DIR / 'feature_scaler.pkl'
    if encoder_path is None:
        encoder_path = ARTIFACTS_DIR / 'label_encoder.pkl'
    
    if scaler_path.exists():
        preprocessor.scaler = joblib.load(scaler_path)
        logger.info(f"Loaded scaler from {scaler_path}")
    
    if encoder_path.exists():
        preprocessor.label_encoder = joblib.load(encoder_path)
        logger.info(f"Loaded encoder from {encoder_path}")
    
    return preprocessor
