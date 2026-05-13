import pandas as pd
import glob
from rapidfuzz import process, fuzz

def merge_idsp():
    print("Loading district master...")
    master_df = pd.read_csv("data/processed/district_master.csv")
    
    print("Loading IDSP data...")
    idsp_files = glob.glob('data/idsp_csv/*.csv')
    idsp_df = pd.concat((pd.read_csv(f) for f in idsp_files), ignore_index=True)
    
    # Clean IDSP data structure
    idsp_df['year'] = pd.to_numeric(idsp_df['year'], errors='coerce')
    idsp_df['week'] = pd.to_numeric(idsp_df['week'], errors='coerce')
    idsp_df = idsp_df.dropna(subset=['year', 'week', 'state', 'district'])
    idsp_df['year'] = idsp_df['year'].astype(int)
    idsp_df['week'] = idsp_df['week'].astype(int)
    
    # We want to match (state, district) names
    unique_places = idsp_df[['state', 'district']].drop_duplicates().dropna()
    print(f"Found {len(unique_places)} unique state-district pairs in IDSP.")
    
    # Create standardized columns for matching
    master_df['state_clean'] = master_df['state_name'].str.lower().str.strip()
    master_df['district_clean'] = master_df['district_name'].str.lower().str.strip()
    
    # Caching matches
    mapping = {}
    
    print("Starting fuzzy matching...")
    for _, row in unique_places.iterrows():
        idsp_s = str(row['state']).lower().strip()
        idsp_d = str(row['district']).lower().strip()
        
        # 1. Broad state match (optional, to filter)
        # Using exact match or very high fuzzy match on state if we want, but letting RapidFuzz search all districts is also fast.
        # It's safer to just search all districts first by combined string to handle cross-state boundary anomalies, 
        # or filter by state. Let's do a combined string approach for simplicity and accuracy.
        
        combined_idsp = f"{idsp_d} {idsp_s}"
        master_df['combined'] = master_df['district_clean'] + " " + master_df['state_clean']
        
        # Get best match
        # Limit search to top 1
        best_match = process.extractOne(
            combined_idsp,
            master_df['combined'].tolist(),
            scorer=fuzz.WRatio
        )
        
        if best_match:
            match_str, score, index = best_match
            matched_district_id = master_df.iloc[index]['district_id']
            mapping[(row['state'], row['district'])] = matched_district_id
        else:
            mapping[(row['state'], row['district'])] = None
            
    print("Mapping district IDs to IDSP dataset...")
    # Apply mapping
    idsp_df['district_id'] = idsp_df.apply(lambda x: mapping.get((x['state'], x['district'])), axis=1)
    
    # Check match rate
    unmatched = idsp_df['district_id'].isna().sum()
    print(f"Matched {len(idsp_df) - unmatched} out of {len(idsp_df)} IDSP records ({unmatched} unmatched).")
    
    # Create outbreak flag
    # Any record in IDSP indicates an outbreak
    outbreaks = idsp_df.groupby(['district_id', 'year', 'week']).size().reset_index(name='disease_count')
    outbreaks['outbreak_flag'] = 1
    
    print("Loading base panel...")
    panel = pd.read_csv("data/processed/district_week_panel.csv")
    
    print("Merging target labels...")
    final_panel = pd.merge(panel, outbreaks[['district_id', 'year', 'week', 'outbreak_flag']], 
                           on=['district_id', 'year', 'week'], how='left')
                           
    # Fill NAs with 0
    final_panel['outbreak_flag'] = final_panel['outbreak_flag'].fillna(0).astype(int)
    
    output_path = "data/processed/panel_with_labels.csv"
    print(f"Saving merged panel to {output_path}...")
    final_panel.to_csv(output_path, index=False)
    
    print(f"Final shape: {final_panel.shape}")
    print(f"Total outbreaks captured: {final_panel['outbreak_flag'].sum()}")
    print("Done!")

if __name__ == "__main__":
    merge_idsp()
