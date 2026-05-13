import pandas as pd
import glob

def build_panel():
    print("Loading district master...")
    districts = pd.read_csv("data/processed/district_master.csv")
    
    print("Loading IDSP data to extract active weeks...")
    idsp_files = glob.glob('data/idsp_csv/*.csv')
    df_idsp = pd.concat((pd.read_csv(f) for f in idsp_files), ignore_index=True)
    
    # Extract unique Year-Week combinations that exist in the reported data
    # This avoids generating week 53 for years that don't have it.
    df_idsp['year'] = pd.to_numeric(df_idsp['year'], errors='coerce')
    df_idsp['week'] = pd.to_numeric(df_idsp['week'], errors='coerce')
    
    weeks = df_idsp[['year', 'week']].dropna().drop_duplicates().astype(int)
    weeks = weeks.sort_values(['year', 'week']).reset_index(drop=True)
    
    print(f"Found {len(weeks)} unique weeks between {weeks['year'].min()} and {weeks['year'].max()}.")
    
    print("Generating cartesian product of Districts x Weeks...")
    panel = pd.merge(districts[['district_id']], weeks, how='cross')
    
    output_path = "data/processed/district_week_panel.csv"
    print(f"Saving panel to {output_path}...")
    panel.to_csv(output_path, index=False)
    
    print(f"Panel shape: {panel.shape}")
    print(panel.head())

if __name__ == "__main__":
    build_panel()
