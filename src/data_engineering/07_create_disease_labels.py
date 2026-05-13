import pandas as pd
import glob
from rapidfuzz import process, fuzz

def create_labels():
    print("Loading IDSP historical data to map multi-class diseases...")
    idsp_files = glob.glob('data/idsp_csv/*.csv')
    idsp_df = pd.concat((pd.read_csv(f) for f in idsp_files), ignore_index=True)
    
    # Clean IDSP strings
    idsp_df['year'] = pd.to_numeric(idsp_df['year'], errors='coerce')
    idsp_df['week'] = pd.to_numeric(idsp_df['week'], errors='coerce')
    idsp_df = idsp_df.dropna(subset=['year', 'week', 'state', 'district', 'disease'])
    
    idsp_df['cases'] = pd.to_numeric(idsp_df['cases'], errors='coerce').fillna(1)
    
    # Map raw disease strings to Core Categories
    def map_disease(name):
        name = str(name).lower()
        if 'dengue' in name or 'chikungunya' in name:
            return 'Dengue/Chikungunya'
        elif 'diarrh' in name or 'cholera' in name or 'add' in name:
            return 'Acute Diarrhoeal Disease'
        elif 'food' in name or 'poison' in name:
            return 'Food Poisoning'
        elif 'malaria' in name or 'falciparum' in name:
            return 'Malaria'
        elif 'typhoid' in name or 'enteric' in name or ('fever' in name and 'viral' not in name):
            return 'Fever/Typhoid'
        elif 'hepatitis' in name or 'jaundice' in name:
            return 'Hepatitis/Jaundice'
        elif 'nipah' in name:
            return 'Nipah Virus'
        elif 'zika' in name:
            return 'Zika Virus'
        elif 'scrub' in name or 'typhus' in name:
            return 'Scrub Typhus'
        elif 'measles' in name:
            return 'Measles'
        elif 'chicken' in name or 'pox' in name:
            return 'Chicken Pox'
        elif 'diphtheria' in name:
            return 'Diphtheria'
        elif 'leptospirosis' in name:
            return 'Leptospirosis'
        elif 'japanese' in name or 'encephalitis' in name or 'aes' in name or 'je' in name:
            return 'Encephalitis (AES/JE)'
        elif 'viral fever' in name:
            return 'Viral Fever'
        elif 'cholera' in name:
            return 'Cholera'
        elif 'anthrax' in name:
            return 'Anthrax'
        elif 'kala' in name or 'azar' in name:
            return 'Kala Azar'
        else:
            return name.title().strip() # Return the specific name safely formatted

    idsp_df['disease_category'] = idsp_df['disease'].apply(map_disease)
    
    # We want to keep only the top N classes, and explicitly drop the rest (no more 'Other' fallback)
    top_categories = idsp_df['disease_category'].value_counts().head(20).index.tolist()
    
    print("Disease Distribution (Top 20):")
    print(idsp_df['disease_category'].value_counts().head(20))
    
    print("Loading district master for mapping...")
    master_df = pd.read_csv("data/processed/district_master.csv")
    master_df['state_clean'] = master_df['state_name'].str.lower().str.strip()
    master_df['district_clean'] = master_df['district_name'].str.lower().str.strip()
    master_df['combined'] = master_df['district_clean'] + " " + master_df['state_clean']
    
    # Re-map IDs using fuzzy logic since we're using original IDSP data again
    unique_places = idsp_df[['state', 'district']].drop_duplicates()
    mapping = {}
    master_combos = master_df['combined'].tolist()
    
    for _, row in unique_places.iterrows():
        combined_idsp = f"{str(row['district']).lower().strip()} {str(row['state']).lower().strip()}"
        best_match = process.extractOne(combined_idsp, master_combos, scorer=fuzz.WRatio)
        if best_match:
            mapping[(row['state'], row['district'])] = master_df.iloc[best_match[2]]['district_id']
            
    idsp_df['district_id'] = idsp_df.apply(lambda x: mapping.get((x['state'], x['district'])), axis=1)
    
    # Filter to only keep top categories
    idsp_df = idsp_df[idsp_df['disease_category'].isin(top_categories)]
    
    # Group by District, Year, Week. If multiple outbreaks, keep the one with max cases
    grouped = idsp_df.sort_values('cases', ascending=False).groupby(['district_id', 'year', 'week'])
    weekly_labels = grouped.first().reset_index()[['district_id', 'year', 'week', 'disease_category']]
    
    print("Loading panel_with_weather...")
    panel = pd.read_csv("data/processed/model_input.csv")
    
    # Dynamic Category Mapping
    category_mapping = {'None': 0}
    for idx, cat in enumerate(top_categories):
        category_mapping[cat] = idx + 1
        
    import json
    with open('src/modeling/artifacts/disease_class_mapping.json', 'w') as f:
        json.dump({v: k for k, v in category_mapping.items()}, f)
    
    print("Merging target multi-labels...")
    final_panel = pd.merge(panel, weekly_labels, on=['district_id', 'year', 'week'], how='left')
    final_panel['disease_category'] = final_panel['disease_category'].fillna('None')
    final_panel['disease_class'] = final_panel['disease_category'].map(category_mapping)
    
    # Drop NaNs if any disease slipped through our top N filter
    final_panel = final_panel.dropna(subset=['disease_class'])
    final_panel['disease_class'] = final_panel['disease_class'].astype(int)
    
    # Sanity check
    print("Class Distributions in Panel:")
    print(final_panel['disease_category'].value_counts().head(20))
    
    out_path = "data/processed/model_input_multiclass.csv"
    final_panel.to_csv(out_path, index=False)
    print(f"Saved {out_path}.")
    
    # Save mapping for the dashboard
    import joblib
    joblib.dump(category_mapping, 'src/modeling/artifacts/disease_mapping.pkl')

if __name__ == "__main__":
    create_labels()
