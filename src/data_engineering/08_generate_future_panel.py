import pandas as pd
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.config import cfg

def generate_future():
    print("Loading historical panel to extract weather metrics...")
    panel = pd.read_csv("data/processed/model_input.csv")
    
    # We want to forecast Year 2026, Weeks 1 to 12
    future_year = cfg.TARGET_FORECAST_YEAR
    future_weeks = list(range(1, cfg.FORECAST_WEEKS + 1))
    
    districts = panel['district_id'].unique()
    
    print(f"Using {cfg.WEATHER_PROXY_YEAR} highly-volatile exact weather patterns as a dynamic proxy for {cfg.TARGET_FORECAST_YEAR}...")
    # Taking a median smooths out all extreme weather, crippling the AI's ability to trigger on anomalies.
    # We use high variance year to preserve realistic climate spikes.
    historical = panel[panel['year'] == cfg.WEATHER_PROXY_YEAR]
    
    weather_proxy = historical[[
        'district_id', 'week',
        'temp_avg_weekly', 'rain_weekly', 'humidity_weekly',
        'rain_lag1', 'rain_lag2', 'rain_lag3', 
        'temp_lag1', 'temp_lag2',
        'season_sin', 'season_cos',
        'rain_4week_sum', 'rain_8week_sum', 'temp_4week_mean',
        'rain_anomaly', 'temp_anomaly',
        'rain_x_temp', 'temp_x_humidity', 'vector_suitability_index'
    ]].copy()
    
    # Extract static population features (which don't change by week)
    static_features = panel.set_index('district_id')[[
        'population_total', 'population_density', 'urban_percent',
        'endemicity_score', 'risk_cluster_id'
    ]].groupby(level=0).max().reset_index()
    
    print("Building 2026 Grid...")
    # Create the base grid
    grid = pd.MultiIndex.from_product([districts, future_weeks], names=['district_id', 'week']).to_frame(index=False)
    grid['year'] = future_year
    
    print("Merging features onto future grid...")
    # Add Weather Proxies
    future_panel = pd.merge(grid, weather_proxy, on=['district_id', 'week'], how='left')
    
    # Add Static Features
    future_panel = pd.merge(future_panel, static_features, on='district_id', how='left')
    
    print(f"Carrying over spatial lag and outbreak momentum from end of {cfg.TRAIN_END_YEAR}...")
    # Get the lag from week 52 of last trained year
    last_known_lag = panel[(panel['year'] == cfg.TRAIN_END_YEAR) & (panel['week'] == panel[panel['year']==cfg.TRAIN_END_YEAR]['week'].max())]
    
    # Map neighbor lag and momentum
    future_panel['neighbor_outbreak_lag1'] = future_panel['district_id'].map(dict(zip(last_known_lag['district_id'], last_known_lag['neighbor_outbreak_lag1']))).fillna(0).astype(int)
    future_panel['outbreak_lag1'] = future_panel['district_id'].map(dict(zip(last_known_lag['district_id'], last_known_lag['outbreak_lag1']))).fillna(0).astype(int)
    future_panel['outbreak_lag2'] = future_panel['district_id'].map(dict(zip(last_known_lag['district_id'], last_known_lag['outbreak_lag2']))).fillna(0).astype(int)
    future_panel['outbreak_count_4w'] = future_panel['district_id'].map(dict(zip(last_known_lag['district_id'], last_known_lag['outbreak_count_4w']))).fillna(0).astype(int)
    
    # Phase 8: Weeks since last outbreak - use the value from end of 2025
    # DO NOT add week number - that creates data leakage!
    # For future predictions, we don't know when outbreaks will occur,
    # so we use the last known value for all weeks
    tslo_dict = dict(zip(last_known_lag['district_id'], last_known_lag['weeks_since_last_outbreak']))
    future_panel['weeks_since_last_outbreak'] = future_panel['district_id'].map(tslo_dict).fillna(520)
    
    print(f"Generated {len(future_panel)} future rows for {future_year} weeks 1-12.")
    
    print("Calculating Structural Density Interactions...")
    future_panel['density_x_outbreak_lag1'] = future_panel['population_density'] * future_panel['outbreak_lag1']
    future_panel['rain_anomaly_x_density'] = future_panel['rain_anomaly'].fillna(0) * future_panel['population_density']
    
    print("Adding regional historical features...")
    # Add district and state historical outbreak rates from end of training period
    districts_df = pd.read_csv("data/processed/district_master.csv")
    
    # Calculate historical rates from the full historical panel
    district_rates = panel.groupby('district_id')['outbreak_flag'].mean().reset_index()
    district_rates.columns = ['district_id', 'district_historical_rate']
    
    # Merge state names and calculate state rates
    panel_with_state = pd.merge(panel, districts_df[['district_id', 'state_name']], on='district_id', how='left')
    state_rates = panel_with_state.groupby('state_name')['outbreak_flag'].mean().reset_index()
    state_rates.columns = ['state_name', 'state_historical_rate']
    
    # Merge district rates
    future_panel = pd.merge(future_panel, district_rates, on='district_id', how='left')
    
    # Merge state rates
    future_panel = pd.merge(future_panel, districts_df[['district_id', 'state_name']], on='district_id', how='left')
    future_panel = pd.merge(future_panel, state_rates, on='state_name', how='left')
    
    # Calculate relative risk
    future_panel['district_relative_risk'] = (
        future_panel['district_historical_rate'] / 
        (future_panel['state_historical_rate'] + 0.001)
    ).clip(0, 10)
    
    # Drop state_name
    future_panel = future_panel.drop(columns=['state_name'])
    
    # Fill any missing values
    future_panel['district_historical_rate'] = future_panel['district_historical_rate'].fillna(0)
    future_panel['state_historical_rate'] = future_panel['state_historical_rate'].fillna(0)
    future_panel['district_relative_risk'] = future_panel['district_relative_risk'].fillna(1.0)
    
    print("Merging Static Graph Spatial Embeddings...")
    graph_cols = ['district_id', 'graph_eigenvector', 'graph_pagerank', 'graph_closeness', 'graph_clustering', 'graph_degree']
    # If panel has these, merge them onto future_panel
    if all(c in panel.columns for c in graph_cols[1:]):
        graph_df = panel[graph_cols].drop_duplicates()
        future_panel = pd.merge(future_panel, graph_df, on='district_id', how='left')
        future_panel = future_panel.fillna(0)
    else:
        print("Warning: Graph embeddings missing from historical panel.")
    
    # Optional: ensure no nulls
    future_panel = future_panel.bfill().ffill()
    
    out_path = f"data/processed/future_panel_{cfg.TARGET_FORECAST_YEAR}.csv"
    future_panel.to_csv(out_path, index=False)
    print(f"Saved to {out_path}.")

if __name__ == "__main__":
    generate_future()
