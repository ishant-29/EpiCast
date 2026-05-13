import pandas as pd
import geopandas as gpd
from rapidfuzz import process, fuzz
import re

def add_population():
    print("Loading base files...")
    panel = pd.read_csv("data/processed/panel_with_labels.csv")
    master_df = pd.read_csv("data/processed/district_master.csv")
    
    panel['district_id'] = panel['district_id'].astype(str)
    master_df['district_id'] = master_df['district_id'].astype(str)
    
    print("Calculating District Areas (sq km) from GADM...")
    boundaries = gpd.read_file("data/processed/district_boundaries.geojson")
    boundaries['district_id'] = boundaries['district_id'].astype(str)
    
    boundaries = boundaries.to_crs(epsg=6933)
    boundaries['area_km2'] = boundaries.geometry.area / 1e6
    master_df = master_df.merge(boundaries[['district_id', 'area_km2']], on='district_id', how='left')
    
    print("Loading Census PCA11...")
    pca = pd.read_excel("data/PCA11-UA-0000.xlsx")
    pca.columns = pca.columns.str.strip()
    
    # Filter for UA level. Usually Level 2 or 3 implies the specific agglomeration entity
    # Let's just group by UA Name directly to avoid level inconsistencies
    pca_ua = pca.dropna(subset=['UA Name', 'TOT_P']).copy()
    pca_ua['clean_name'] = pca_ua['UA Name'].astype(str).apply(lambda x: re.sub(r'\(.*?\)', '', x).strip())
    
    # Get the max TOT_P for each UA Name (to avoid double counting if there are multiple levels inside a UA)
    # The highest total population will represent the entire UA
    pop_df = pca_ua.groupby('clean_name')['TOT_P'].max().reset_index()
    pop_df.rename(columns={'TOT_P': 'population_total'}, inplace=True)
    
    pop_df['urban_percent'] = 100.0 
    
    print(f"Extracted {len(pop_df)} Urban Agglomerations/Cities from PCA11.")
    
    print("Fuzzy matching Census districts to GADM Master...")
    master_districts = master_df['district_name'].str.lower().str.strip().tolist()
    
    mapping = {}
    for _, row in pop_df.iterrows():
        census_name = str(row['clean_name']).lower().strip()
        
        if census_name in master_districts:
            idx = master_districts.index(census_name)
            matched_id = master_df.iloc[idx]['district_id']
        else:
            best_match = process.extractOne(census_name, master_districts, scorer=fuzz.WRatio)
            if best_match and best_match[1] > 85:
                matched_id = master_df.iloc[best_match[2]]['district_id']
            else:
                matched_id = None
        
        mapping[row['clean_name']] = matched_id
    
    pop_df['district_id'] = pop_df['clean_name'].map(mapping)
    pop_df = pop_df.dropna(subset=['district_id'])
    
    agg_pop = pop_df.groupby('district_id').agg({
        'population_total': 'sum',
        'urban_percent': 'mean'
    }).reset_index()
    
    master_df = master_df.merge(agg_pop, on='district_id', how='left')
    
    # Impute missing
    master_df['population_total'] = master_df['population_total'].fillna(master_df['population_total'].median())
    master_df['urban_percent'] = master_df['urban_percent'].fillna(0.0)
    
    master_df['population_density'] = master_df['population_total'] / master_df['area_km2']
    master_df['population_density'] = master_df['population_density'].fillna(master_df['population_density'].median())
    
    print("Merging static population features into the panel...")
    final_panel = pd.merge(panel, master_df[['district_id', 'population_total', 'population_density', 'urban_percent']], 
                           on='district_id', how='left')
                           
    output_path = "data/processed/panel_with_population.csv"
    print(f"Saving merged panel to {output_path}...")
    final_panel.to_csv(output_path, index=False)
    
    print("Done!")
    print(final_panel.head())

if __name__ == "__main__":
    add_population()
