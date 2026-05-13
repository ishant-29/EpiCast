import pandas as pd
import geopandas as gpd
import numpy as np

def compute_spatial_lag():
    print("Loading weather panel...")
    panel = pd.read_csv("data/processed/panel_with_weather.csv")
    panel['district_id'] = panel['district_id'].astype(str)
    
    print("Loading district boundaries...")
    gdf = gpd.read_file("data/processed/district_boundaries.geojson")
    gdf['district_id'] = gdf['district_id'].astype(str)
    
    print("Computing spatial adjacencies...")
    # sjoin with itself to find intersecting geometries
    # predicate='intersects' finds touching polygons, buffering slightly prevents precision issues
    gdf_buffer = gdf.copy()
    
    # Reproject to EPSG:6933 to do buffer in meters, buffer by 100m to catch near misses
    gdf_buffer = gdf_buffer.to_crs(epsg=6933)
    gdf_buffer.geometry = gdf_buffer.geometry.buffer(100)
    
    # Spatial join
    adjacency = gpd.sjoin(gdf_buffer, gdf_buffer, how='inner', predicate='intersects')
    
    # We get district_id_left and district_id_right. We want to exclude left == right.
    adjacency = adjacency[adjacency['district_id_left'] != adjacency['district_id_right']]
    
    adj_pairs = adjacency[['district_id_left', 'district_id_right']].drop_duplicates()
    adj_pairs.rename(columns={'district_id_left': 'district_id', 'district_id_right': 'neighbor_id'}, inplace=True)
    
    print(f"Computed {len(adj_pairs)} neighbor relationships.")
    adj_pairs.to_csv("data/processed/district_adjacencies.csv", index=False)
    print("Saved district_adjacencies.csv for PyVis Network Graphing.")
    
    print("Shifting outbreak flag by 1 week...")
    panel = panel.sort_values(by=['district_id', 'year', 'week'])
    
    # Create Temporal Outbreak Momentum
    panel['outbreak_lag1'] = panel.groupby('district_id')['outbreak_flag'].shift(1)
    panel['outbreak_lag2'] = panel.groupby('district_id')['outbreak_flag'].shift(2)
    panel['outbreak_count_4w'] = panel.groupby('district_id')['outbreak_flag'].shift(1).rolling(window=4, min_periods=1).sum().reset_index(0, drop=True)
    panel['outbreak_count_8w'] = panel.groupby('district_id')['outbreak_flag'].shift(1).rolling(window=8, min_periods=1).sum().reset_index(0, drop=True)
    panel['outbreak_any_4w'] = (panel['outbreak_count_4w'] > 0).astype(int)
    panel['outbreak_any_8w'] = (panel['outbreak_count_8w'] > 0).astype(int)
    
    # Endemicity Score (Expanding historical mean of outbreak frequency)
    panel['endemicity_score'] = panel.groupby('district_id')['outbreak_flag'].shift(1).expanding().mean().reset_index(0, drop=True)
    panel['endemicity_score'] = panel['endemicity_score'].fillna(0)    
    
    print("Phase 9: District Risk Profiling (Unsupervised KMeans Clustering)...")
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    
    # Create static profiles for each district based on their all-time averages
    district_profiles = panel.groupby('district_id').agg(
        avg_density=('population_density', 'first'),
        avg_urban=('urban_percent', 'first'),
        total_outbreaks=('outbreak_flag', 'sum'),
        avg_rain=('rain_weekly', 'mean'),
        avg_temp=('temp_avg_weekly', 'mean')
    ).reset_index()
    
    scaler = StandardScaler()
    profile_features = scaler.fit_transform(district_profiles[['avg_density', 'avg_urban', 'total_outbreaks', 'avg_rain', 'avg_temp']])
    
    # Cluster into 4 core risk archetypes
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    district_profiles['risk_cluster_id'] = kmeans.fit_predict(profile_features)
    
    # Merge cluster ID back to main panel
    panel = pd.merge(panel, district_profiles[['district_id', 'risk_cluster_id']], on='district_id', how='left')
    
    # Phase 8: Time Since Last Outbreak (TSLO)
    # Forward fill the week number of the last outbreak to calculate difference
    # Identify weeks where outbreak_flag == 1
    panel['outbreak_week_abs'] = np.where(panel['outbreak_flag'] == 1, panel.index, np.nan) 
    # This requires a continuous index counter rather than just week number to cross years.
    # A simple sequential counter per district works best:
    panel['district_seq_idx'] = panel.groupby('district_id').cumcount()
    panel['last_outbreak_idx'] = np.where(panel['outbreak_flag'] == 1, panel['district_seq_idx'], np.nan)
    # Forward fill the last outbreak index
    panel['last_outbreak_idx'] = panel.groupby('district_id')['last_outbreak_idx'].ffill().shift(1) # shift 1 to avoid data leakage
    # Calculate weeks since
    panel['weeks_since_last_outbreak'] = panel['district_seq_idx'] - panel['last_outbreak_idx']
    # For districts that have NEVER had an outbreak, fill with a large cap (e.g. 520 weeks = 10 years)
    panel['weeks_since_last_outbreak'] = panel['weeks_since_last_outbreak'].fillna(520).clip(upper=520)
    
    # Clean up intermediate cols
    panel = panel.drop(columns=['outbreak_week_abs', 'district_seq_idx', 'last_outbreak_idx'], errors='ignore')
    # DataFrame of just the shifted lags for merging
    lag_df = panel[['district_id', 'year', 'week', 'outbreak_lag1', 'outbreak_count_4w']].copy()
    lag_df.rename(columns={
        'district_id': 'neighbor_id', 
        'outbreak_lag1': 'neighbor_lag',
        'outbreak_count_4w': 'neighbor_count_4w'
    }, inplace=True)
    
    print("Applying spatial lag across neighbors...")
    # Merge adjacency pairs with lag_df
    expanded = pd.merge(adj_pairs, lag_df, on='neighbor_id', how='inner')
    
    # For each district/year/week, take the max of neighbor_lag and sum of neighbor_count_4w
    spatial_lag = expanded.groupby(['district_id', 'year', 'week']).agg({
        'neighbor_lag': 'max',
        'neighbor_count_4w': 'sum'
    }).reset_index()
    
    spatial_lag.rename(columns={
        'neighbor_lag': 'neighbor_outbreak_lag1',
        'neighbor_count_4w': 'neighbor_outbreak_count_4w'
    }, inplace=True)
    
    print("Merging spatial lag into final panel...")
    final_panel = pd.merge(panel, spatial_lag, on=['district_id', 'year', 'week'], how='left')
    
    final_panel['neighbor_outbreak_lag1'] = final_panel['neighbor_outbreak_lag1'].fillna(0).astype(int)
    final_panel['neighbor_outbreak_count_4w'] = final_panel['neighbor_outbreak_count_4w'].fillna(0).astype(int)
    
    # Fill NA for momentum features
    for col in ['outbreak_lag1', 'outbreak_lag2', 'outbreak_count_4w', 'outbreak_count_8w', 'outbreak_any_4w', 'outbreak_any_8w']:
        final_panel[col] = final_panel[col].fillna(0).astype(int)
    
    output_path = "data/processed/model_input.csv"
    
    # Phase 10: Advanced Density Interactions
    print("Computing advanced density interaction terms...")
    final_panel['density_x_outbreak_lag1'] = final_panel['population_density'] * final_panel['outbreak_lag1']
    final_panel['rain_anomaly_x_density'] = final_panel['rain_anomaly'].fillna(0) * final_panel['population_density']
    
    # Phase 11: OPTION 4 - Regional Historical Features (for better regional predictions)
    print("Computing regional historical outbreak rates...")
    # Calculate historical outbreak rate per district (up to current point in time)
    final_panel = final_panel.sort_values(['district_id', 'year', 'week'])
    final_panel['district_historical_rate'] = (
        final_panel.groupby('district_id')['outbreak_flag']
        .shift(1)  # Shift to avoid leakage
        .expanding()
        .mean()
        .reset_index(0, drop=True)
    )
    final_panel['district_historical_rate'] = final_panel['district_historical_rate'].fillna(0)
    
    # Calculate state-level historical outbreak rate
    # First, merge state names
    districts_df = pd.read_csv("data/processed/district_master.csv")
    
    # FIX: Ensure district_id types match
    final_panel['district_id'] = final_panel['district_id'].astype(str)
    districts_df['district_id'] = districts_df['district_id'].astype(str)
    
    final_panel = pd.merge(
        final_panel, 
        districts_df[['district_id', 'state_name']], 
        on='district_id', 
        how='left'
    )
    
    # Calculate state historical rate
    final_panel = final_panel.sort_values(['state_name', 'year', 'week'])
    final_panel['state_historical_rate'] = (
        final_panel.groupby('state_name')['outbreak_flag']
        .shift(1)
        .expanding()
        .mean()
        .reset_index(0, drop=True)
    )
    final_panel['state_historical_rate'] = final_panel['state_historical_rate'].fillna(0)
    
    # Calculate relative risk (district rate vs state rate)
    final_panel['district_relative_risk'] = (
        final_panel['district_historical_rate'] / 
        (final_panel['state_historical_rate'] + 0.001)  # Avoid division by zero
    ).clip(0, 10)  # Cap at 10x
    
    # Drop state_name as it's categorical and not needed for modeling
    final_panel = final_panel.drop(columns=['state_name'])
    
    print(f"Added regional features: district_historical_rate, state_historical_rate, district_relative_risk")
    
    print(f"Saving FINAL model dataset to {output_path}...")
    final_panel.to_csv(output_path, index=False)
    
    print("Done!")
    print(final_panel.head())

if __name__ == "__main__":
    compute_spatial_lag()
