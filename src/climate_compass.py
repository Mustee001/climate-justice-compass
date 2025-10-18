#!/usr/bin/env python3
"""
Climate Justice Compass
SDG 13: Climate Action
Author: [Your Name]
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

def load_and_merge_data():
    print("📥 Loading global data from open sources...")
    
    try:
        co2_df = pd.read_csv("https://raw.githubusercontent.com/open-numbers/ddf--open_numbers--world_development_indicators/master/ddf--datapoints--en_atm_co2e_kt--by--geo--time.csv")
        gdp_df = pd.read_csv("https://raw.githubusercontent.com/open-numbers/ddf--open_numbers--world_development_indicators/master/ddf--datapoints--ny_gdp_pcap_cd--by--geo--time.csv")
        pop_df = pd.read_csv("https://raw.githubusercontent.com/open-numbers/ddf--open_numbers--world_development_indicators/master/ddf--datapoints--sp_pop_totl--by--geo--time.csv")
        gain_df = pd.read_csv("https://raw.githubusercontent.com/ndgain/gain-indices/main/data/country_data/GAIN/Country%20Data%20CSV%20Format/GAIN%20Country%20Data%202022.csv")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        print("💡 Tip: If blocked, we'll switch to local CSVs.")
        return None

    def get_latest(df, value_col, geo_col='geo', time_col='time'):
        df = df.sort_values(time_col).groupby(geo_col).last().reset_index()
        return df[[geo_col, value_col]].rename(columns={geo_col: 'country', value_col: value_col})

    co2_latest = get_latest(co2_df, 'en_atm_co2e_kt')
    gdp_latest = get_latest(gdp_df, 'ny_gdp_pcap_cd')
    pop_latest = get_latest(pop_df, 'sp_pop_totl')
    
    gain_clean = gain_df[['Name', 'Vulnerability']].rename(columns={'Name': 'country', 'Vulnerability': 'vulnerability'})

    merged = co2_latest.merge(gdp_latest, on='country', how='inner')
    merged = merged.merge(pop_latest, on='country', how='inner')
    merged = merged.merge(gain_clean, on='country', how='inner')
    merged = merged.dropna()
    merged['co2_per_capita'] = merged['en_atm_co2e_kt'] / merged['sp_pop_totl']
    
    print(f"✅ Successfully merged data for {len(merged)} countries.")
    return merged

def cluster_countries(data):
    print("🧩 Performing K-Means clustering (4 groups)...")
    features = ['en_atm_co2e_kt', 'ny_gdp_pcap_cd', 'vulnerability']
    X = data[features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).dropna()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=4, random_state=42)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    data.loc[X.index, 'cluster'] = cluster_labels
    return data, X.index

def visualize_and_save(data, valid_idx):
    print("🌐 Generating Climate Justice visualization...")
    
    # Map clusters to meaningful labels (based on analysis)
    cluster_means = data.loc[valid_idx].groupby('cluster')[['en_atm_co2e_kt', 'vulnerability']].mean()
    cluster_means['label'] = ''
    
    for idx in cluster_means.index:
        co2 = cluster_means.loc[idx, 'en_atm_co2e_kt']
        vuln = cluster_means.loc[idx, 'vulnerability']
        if co2 > cluster_means['en_atm_co2e_kt'].median() and vuln < cluster_means['vulnerability'].median():
            cluster_means.loc[idx, 'label'] = "High Emitter, Low Risk"
        elif co2 <= cluster_means['en_atm_co2e_kt'].median() and vuln >= cluster_means['vulnerability'].median():
            cluster_means.loc[idx, 'label'] = "Low Emitter, High Risk"  # Priority!
        elif co2 > cluster_means['en_atm_co2e_kt'].median() and vuln >= cluster_means['vulnerability'].median():
            cluster_means.loc[idx, 'label'] = "High Emitter, High Risk"
        else:
            cluster_means.loc[idx, 'label'] = "Low Emitter, Low Risk"
    
    label_map = cluster_means['label'].to_dict()
    data.loc[valid_idx, 'group'] = data.loc[valid_idx, 'cluster'].map(label_map)
    
    # Save priority countries
    priority = data.loc[valid_idx][data.loc[valid_idx, 'group'] == "Low Emitter, High Risk"]
    priority[['country', 'en_atm_co2e_kt', 'vulnerability']].to_csv("notebooks/priority_countries.csv", index=False)
    print(f"\n🚨 Found {len(priority)} Climate Justice Priority Countries.")
    print("💾 Saved to: notebooks/priority_countries.csv")
    
    # Create interactive plot
    fig = px.scatter(
        data.loc[valid_idx],
        x='ny_gdp_pcap_cd',
        y='vulnerability',
        size='en_atm_co2e_kt',
        color='group',
        hover_name='country',
        title="🌍 Climate Justice Compass: Emissions vs. Vulnerability",
        labels={
            'ny_gdp_pcap_cd': 'GDP per Capita (USD)',
            'vulnerability': 'Climate Vulnerability Score',
            'en_atm_co2e_kt': 'CO2 Emissions (kt)'
        }
    )
    fig.write_html("notebooks/climate_compass.html")
    print("🌐 Interactive map saved to: notebooks/climate_compass.html")

def main():
    data = load_and_merge_data()
    if data is None:
        return
    data, valid_idx = cluster_countries(data)
    visualize_and_save(data, valid_idx)
    print("\n✅ Climate Justice Compass built successfully!")
    print("👉 Open 'notebooks/climate_compass.html' in the file explorer to view.")

if __name__ == "__main__":
    main()
