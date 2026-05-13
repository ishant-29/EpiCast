import os

class PipelineConfig:
    # --- Temporal Settings ---
    # The year the model is trained up to (end of ground truth data)
    TRAIN_END_YEAR = 2025
    
    # The future year we are attempting to forecast
    TARGET_FORECAST_YEAR = 2026
    
    # The number of weeks into the future year to predict (e.g. 1-12)
    FORECAST_WEEKS = 52
    
    # The historical year used as a weather proxy for the future year (using high volatility year)
    WEATHER_PROXY_YEAR = 2023
    
    # --- UI & Governance Settings ---
    # The minimum probability required for a district to be 'High Risk'
    # NOTE: This acts as a floor, but dynamic variance-based thresholds override this in Phase 8
    MIN_HIGH_RISK_PROB_FLOOR = 0.10
    
    # Trend slope required to trigger a "Huge Jump" actionable alert
    RISK_JUMP_THRESHOLD = 0.30
    
    # Top N disease categories to retain natively before discarding
    TOP_N_DISEASE_CATEGORIES = 20

# Global config instance
cfg = PipelineConfig()
