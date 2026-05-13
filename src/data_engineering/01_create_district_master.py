import geopandas as gpd
import pandas as pd
import pathlib

def create_district_master():
    input_path = "data/datameet_districts/2011_Dist.shp"
    output_dir = "data/processed"
    output_csv = f"{output_dir}/district_master.csv"
    output_geojson = f"{output_dir}/district_boundaries.geojson"
    
    # Ensure output directory exists
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"Loading official Survey of India dataset from {input_path}...")
    gdf = gpd.read_file(input_path)
    print("Reprojecting to standard EPSG:4326 layout...")
    if gdf.crs != "EPSG:4326":
        gdf = gdf.to_crs(epsg=4326)
    
    print("Computing centroids...")
    # Calculate centroids (using a projected CRS is better for accurate centroids, but for rough lat/lon we can use EPSG:4326)
    # GADM is usually EPSG:4326. We will compute centroids directly which might give UserWarning, 
    # but it's acceptable for this granularity.
    centroids = gdf.geometry.centroid
    
    print("Extracting attributes...")
    # Construct the master dataframe
    df = pd.DataFrame({
        'district_id': gdf.index.astype(str),
        'district_name': gdf['DISTRICT'],
        'state_name': gdf['ST_NM'],
        'latitude_centroid': centroids.y,
        'longitude_centroid': centroids.x
    })
    
    print(f"Saving to {output_csv}...")
    df.to_csv(output_csv, index=False)
    
    # We may need the geojson for spatial lag calculation later
    # To save space, we will just keep id and geometry
    gdf['district_id'] = gdf.index.astype(str)
    gdf_filtered = gdf[['district_id', 'geometry']]
    # Saving to geojson
    print(f"Saving boundaries to {output_geojson}...")
    gdf_filtered.to_file(output_geojson, driver='GeoJSON')
    
    print("District Master List created successfully.")
    print(f"Total districts encoded: {len(df)}")
    print(df.head())

if __name__ == "__main__":
    create_district_master()
