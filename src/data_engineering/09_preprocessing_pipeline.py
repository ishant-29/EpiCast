import os
import sys
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Dynamically set project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_READY_DIR = PROJECT_ROOT / "data" / "model_ready"

class DataPreprocessor:
    """
    An industrial-grade preprocessing pipeline for cHeal epidemiological modeling.
    Handles data loading, train-test splitting (without leakage), outlier capping, 
    missing value imputation, standard scaling, and SMOTE for target balancing.
    """
    
    def __init__(self, data_path: Path, output_dir: Path, target_col: str = 'outbreak_flag'):
        self.data_path = data_path
        self.output_dir = output_dir
        self.target_col = target_col
        self.imputer = SimpleImputer(strategy='median')
        self.scaler = StandardScaler()
        self.outlier_cols = ['temp_avg_weekly', 'rain_weekly', 'population_density']
        
        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def _cap_outliers_iqr(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """
        Caps outliers using IQR method. To prevent target leakage, limits are calculated
        ONLY on the training set and applied to both train and test.
        """
        df_capped = df.copy()
        
        if is_train:
            self.iqr_bounds_ = {}
            for col in self.outlier_cols:
                if col in df.columns:
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    self.iqr_bounds_[col] = (lower_bound, upper_bound)
                    df_capped[col] = np.clip(df[col], lower_bound, upper_bound)
        else:
            for col in self.outlier_cols:
                if col in df.columns and hasattr(self, 'iqr_bounds_'):
                    lower_bound, upper_bound = self.iqr_bounds_[col]
                    df_capped[col] = np.clip(df[col], lower_bound, upper_bound)
                    
        return df_capped

    def run_pipeline(self):
        """Executes the full end-to-end preprocessing flow."""
        logger.info(f"Loading dataset from {self.data_path}")
        df = pd.read_csv(self.data_path)
        
        # 1. Feature selection & Spilt
        # We drop identifiers to prevent the model from memoizing row context
        drop_cols = ['district_id', 'year', 'week', self.target_col]
        features = [c for c in df.columns if c not in drop_cols]
        
        X = df[features]
        y = df[self.target_col]
        
        logger.info(f"Total shape: {df.shape}. Target class distribution: {dict(y.value_counts())}")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=42
        )
        logger.info(f"Split completed. X_train: {X_train.shape}, X_test: {X_test.shape}")
        
        # 2. Imputation
        logger.info("Imputing missing values using median strategy...")
        X_train_imp = pd.DataFrame(self.imputer.fit_transform(X_train), columns=X_train.columns)
        X_test_imp = pd.DataFrame(self.imputer.transform(X_test), columns=X_test.columns)
        
        # 3. Outlier Capping
        logger.info("Applying IQR capping to extreme meteorological/population data...")
        X_train_cap = self._cap_outliers_iqr(X_train_imp, is_train=True)
        X_test_cap = self._cap_outliers_iqr(X_test_imp, is_train=False)
        
        # 4. Feature Scaling 
        logger.info("Applying StandardScaler...")
        X_train_scaled = pd.DataFrame(self.scaler.fit_transform(X_train_cap), columns=X_train_cap.columns)
        X_test_scaled = pd.DataFrame(self.scaler.transform(X_test_cap), columns=X_test_cap.columns)
        
        # 5. SMOTE oversampling ONLY on the training data
        logger.info("Applying SMOTE to balance the training target class...")
        smote = SMOTE(random_state=42, n_jobs=-1)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
        
        logger.info(f"Post-SMOTE target distribution: {dict(y_train_resampled.value_counts())}")
        
        # 6. Save artifacts
        logger.info(f"Saving preprocessed data and transformers to {self.output_dir}...")
        
        # Save preprocessed splits
        X_train_resampled.to_csv(self.output_dir / "X_train_scaled_smote.csv", index=False)
        y_train_resampled.to_csv(self.output_dir / "y_train_smote.csv", index=False)
        
        X_test_scaled.to_csv(self.output_dir / "X_test_scaled.csv", index=False)
        y_test.to_csv(self.output_dir / "y_test.csv", index=False)
        
        # Save fitted transformers (needed for production inference pipelines later)
        joblib.dump(self.imputer, self.output_dir / "median_imputer.pkl")
        joblib.dump(self.scaler, self.output_dir / "standard_scaler.pkl")
        joblib.dump(self.iqr_bounds_, self.output_dir / "iqr_bounds.pkl")
        
        logger.info("Pipeline execution completed successfully.")
        
if __name__ == "__main__":
    try:
        input_data = DATA_PROCESSED_DIR / "model_input.csv"
        
        if not input_data.exists():
            logger.error(f"Input file not found at {input_data}. Have previous pipelines been run?")
            sys.exit(1)
            
        pipeline = DataPreprocessor(data_path=input_data, output_dir=MODEL_READY_DIR)
        pipeline.run_pipeline()
    except Exception as e:
        logger.exception("An error occurred during the preprocessing pipeline.")
        sys.exit(1)
