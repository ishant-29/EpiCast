import streamlit as st
import pandas as pd
import geopandas as gpd
import folium
from streamlit_folium import st_folium
import json
import os
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    print("Warning: Groq API not available. AI features will be disabled.")
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components
from dotenv import load_dotenv

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.config import cfg

load_dotenv()

st.set_page_config(
    page_title=f"EpiCast — Outbreak Intelligence {cfg.TARGET_FORECAST_YEAR}",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── EpiCast Premium CSS with Animations ──
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,400;9..144,500;9..144,600&family=Inter:wght@300;400;500;600&display=swap');
    
    /* ── Keyframe Animations ── */
    @keyframes epicFadeIn { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
    @keyframes epicSlideRight { from { opacity:0; transform:translateX(-20px); } to { opacity:1; transform:translateX(0); } }
    @keyframes epicScaleIn { from { opacity:0; transform:scale(0.95); } to { opacity:1; transform:scale(1); } }
    @keyframes epicPulse { 0%,100%{opacity:1} 50%{opacity:0.6} }
    @keyframes epicGlow { 0%,100%{box-shadow:0 0 0 0 rgba(141,122,94,0)} 50%{box-shadow:0 0 20px 2px rgba(141,122,94,0.08)} }
    @keyframes epicBorderShimmer { 0%{border-color:var(--border-color)} 50%{border-color:rgba(141,122,94,0.4)} 100%{border-color:var(--border-color)} }
    
    .stApp {
        background: var(--bg-radial);
        color: var(--text-main);
        font-family: 'Inter', sans-serif;
    }
    
    /* Editorial Layout Spacing */
    .block-container {
        padding-top: 5rem !important;
        padding-bottom: 6rem !important;
        max-width: 1400px !important;
        animation: epicFadeIn 0.5s cubic-bezier(0.19, 1, 0.22, 1) both;
    }
    
    h1, h2, h3, h4, h5 {
        font-family: 'Fraunces', serif !important;
        font-weight: 400 !important;
        letter-spacing: -0.02em !important;
        color: var(--text-main) !important;
    }
    
    /* ── Animated Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 32px;
        background-color: transparent;
        border-bottom: 1px solid var(--border-color);
        padding-bottom: 8px;
        margin-bottom: 48px;
        animation: epicFadeIn 0.4s ease both;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: auto;
        padding: 4px 0px;
        background-color: transparent;
        color: var(--text-label);
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 500;
        border: none;
        border-bottom: 2px solid transparent;
        transition: all 0.4s cubic-bezier(0.19, 1, 0.22, 1);
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-main);
    }
    
    .stTabs [aria-selected="true"] {
        color: var(--text-main) !important;
        border-bottom: 2px solid var(--text-main) !important;
        background: transparent !important;
    }
    
    [data-baseweb="tab-highlight"] {
        background-color: transparent !important;
    }
    
    /* ── Animated Dividers ── */
    hr {
        margin: 3.5rem 0 !important;
        border: 0;
        border-top: 1px solid var(--border-color);
        animation: epicFadeIn 0.3s ease both;
    }
    
    /* ── Plotly Charts Hover Lift ── */
    div.stPlotlyChart {
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        border-radius: 4px;
    }
    div.stPlotlyChart:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.04);
    }
    
    /* ── Dataframe Table Animation ── */
    div[data-testid="stDataFrame"] {
        animation: epicFadeIn 0.5s ease both;
        animation-delay: 0.15s;
    }
    
    /* ── Section Headers Entrance ── */
    h3, h4 {
        animation: epicSlideRight 0.5s cubic-bezier(0.19, 1, 0.22, 1) both !important;
    }
    
    /* Hide Default Streamlit Elements for a clean look */
    #MainMenu, footer, header {visibility: hidden;}
    [data-testid="stHeader"] {background: transparent !important;}
    
    /* Force sidebar to always be visible */
    section[data-testid="stSidebar"] {
        min-width: 300px !important;
        max-width: 300px !important;
        width: 300px !important;
        transform: translateX(0) !important;
    }
    [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Theme Engine ──
st.session_state.theme = 'light'

with open("src/visualization/assets/themes.json", "r") as f:
    THEMES = json.load(f)

th = THEMES['light']

with open("src/visualization/assets/light_theme.css", "r") as f:
    LIGHT_CSS = "<style>" + f.read() + "</style>"

st.markdown(LIGHT_CSS, unsafe_allow_html=True)

# ── Plotly Theme (Aesop Muted Earthy) ──
PLT = dict(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter, sans-serif', color=th['text_muted'], size=11),
    margin=dict(l=10, r=10, t=30, b=10),
    xaxis=dict(gridcolor=th['plotly_grid'], zerolinecolor='rgba(0,0,0,0)', tickfont=dict(color=th['text_label']), showline=False),
    yaxis=dict(gridcolor=th['plotly_grid'], zerolinecolor='rgba(0,0,0,0)', tickfont=dict(color=th['text_label']), showline=False),
)

DISEASE_EMOJI = {
    'Acute Diarrhoeal Disease': '💧', 'Dengue/Chikungunya': '🦟', 'Malaria': '🦟',
    'Measles': '🔴', 'Chicken Pox': '🟡', 'Hepatitis/Jaundice': '🟠',
    'Fever/Typhoid': '🤒', 'Food Poisoning': '🍽️', 'Encephalitis (AES/JE)': '🧠',
    'Mumps': '😷', 'Leptospirosis': '🐀', 'Rabies': '🐕', 'Diphtheria': '💉',
    'Anthrax': '☣️', 'Scrub Typhus': '🔬', 'H1N1': '🫁', 'Zika Virus': '🦠',
    'Viral Fever': '🌡️', 'Rubella': '🩺', 'Dysentery': '💧', 'None': '✅',
}
RC = {'High': th['risk_high'], 'Medium': th['risk_med'], 'Low': th['risk_low']}

@st.cache_data
def load_data():
    # Try new prediction format first, fall back to old format
    pred_file = f"data/processed/predictions_{cfg.TARGET_FORECAST_YEAR}.csv"
    if not os.path.exists(pred_file):
        pred_file = f"data/processed/predictions_{cfg.TARGET_FORECAST_YEAR}_with_shap.csv"
    
    df = pd.read_csv(pred_file)
    
    # Standardize column names for compatibility
    if 'outbreak_probability' in df.columns:
        df['probability'] = df['outbreak_probability']
    if 'outbreak_prediction' not in df.columns and 'outbreak_flag' in df.columns:
        df['outbreak_prediction'] = df['outbreak_flag']
    
    df['predicted_disease'] = df['predicted_disease'].fillna('None')
    df['district_id'] = df['district_id'].astype(str)
    
    master = pd.read_csv("data/processed/district_master.csv")
    master['district_id'] = master['district_id'].astype(str)
    
    geo = "data/processed/district_boundaries_lite.geojson"
    if not os.path.exists(geo): geo = "data/processed/district_boundaries.geojson"
    gdf = gpd.read_file(geo)
    gdf['district_id'] = gdf['district_id'].astype(str)
    
    df = df.merge(master[['district_id', 'state_name', 'district_name']], on='district_id', how='left')
    
    # Convert week to month (~4 weeks per month)
    df['month'] = pd.to_datetime(df['year'].astype(str) + df['week'].astype(str).str.zfill(2) + '1', format='%Y%W%w').dt.month
    
    # Rank risk levels so we can pick the worst across the 4 weeks
    risk_rank = {'High': 3, 'Medium': 2, 'Low': 1}
    df['_risk_rank'] = df['risk_level'].map(risk_rank).fillna(0).astype(int)
    
    # Aggregate ~4 weekly rows into 1 monthly row per district
    def agg_month(g):
        s = {}
        s['year'] = g['year'].iloc[0]
        # Take the mean probability across the weeks in this month
        s['probability'] = g['probability'].mean()
        # Sum projected cases across weeks
        s['projected_cases'] = g['projected_cases'].sum()
        # Keep the original risk_level — take the worst (highest rank) seen in any week
        worst_idx = g['_risk_rank'].idxmax()
        s['risk_level'] = g.loc[worst_idx, 'risk_level']
        # Pick the most frequent actual disease (ignore 'No Outbreak' and 'None')
        real = g[~g['predicted_disease'].isin(['No Outbreak', 'None'])]['predicted_disease']
        if not real.empty:
            s['predicted_disease'] = real.mode().iloc[0]
        else:
            s['predicted_disease'] = 'None'
        # Carry forward district metadata
        s['state_name'] = g['state_name'].iloc[0]
        s['district_name'] = g['district_name'].iloc[0]
        return pd.Series(s)
    
    monthly_df = df.groupby(['district_id', 'month']).apply(agg_month).reset_index()
    # Ensure correct dtypes
    monthly_df['probability'] = monthly_df['probability'].astype(float)
    monthly_df['projected_cases'] = monthly_df['projected_cases'].astype(int)
    return monthly_df, gdf

def render_hero_banner(selected_month, high, med, low, nopi, top_disease, total_cases, n_total):
    with open("src/visualization/assets/hero_banner.html", "r", encoding="utf-8") as f:
        hero_html = f.read()
    
    month_names = {1:'January', 2:'February', 3:'March', 4:'April', 5:'May', 6:'June', 
                   7:'July', 8:'August', 9:'September', 10:'October', 11:'November', 12:'December'}
    month_str = month_names.get(selected_month, str(selected_month))
    
    hero_html = hero_html.replace("[[TARGET_FORECAST_YEAR]]", str(cfg.TARGET_FORECAST_YEAR))
    hero_html = hero_html.replace("[[SELECTED_WEEK]]", month_str)
    hero_html = hero_html.replace("[[TRAIN_YEARS]]", str(cfg.TRAIN_END_YEAR - 2009 + 1))
    hero_html = hero_html.replace("[[HIGH_COUNT]]", str(high))
    hero_html = hero_html.replace("[[MED_COUNT]]", str(med))
    hero_html = hero_html.replace("[[LOW_COUNT]]", str(low))
    hero_html = hero_html.replace("[[NOPI_PCT]]", f"{nopi*100:.1f}")
    hero_html = hero_html.replace("[[TOP_DISEASE]]", str(top_disease))
    hero_html = hero_html.replace("[[TOTAL_CASES]]", f"{total_cases:,}")
    hero_html = hero_html.replace("[[N_TOTAL]]", str(n_total))
    
    # Use st.components.v1.html for complex HTML components with custom heights
    components.html(hero_html, height=220, scrolling=False)

def render_threat_board(current_df):
    st.markdown("<h4 style='margin-bottom: 24px;'>Regional Intelligence Log</h4>", unsafe_allow_html=True)
    risk_order = {'High': 3, 'Medium': 2, 'Low': 1}
    current_df['risk_rank'] = current_df['risk_level'].map(risk_order)
    top_d = current_df[current_df['risk_level'] != 'Low'].sort_values(by=['risk_rank', 'probability'], ascending=[False, False]).head(15)
    
    if top_d.empty:
        st.info("No elevated risks reported for this period.")
    else:
        # Editorial Table Styling
        ddf = top_d.copy()
        ddf['Threat'] = ddf['predicted_disease'].map(lambda d: f"{d}")
        ddf['Risk'] = ddf['risk_level'].map(lambda r: f"{r.upper()}")
        ddf['Prob.'] = (ddf['probability'] * 100).map(lambda p: f"{p:.1f}%")
        
        show = ddf[['Risk', 'district_name', 'state_name', 'Threat', 'projected_cases', 'Prob.']].rename(columns={'district_name': 'District', 'state_name': 'Province', 'projected_cases': 'Est. Cases'})
        
        st.dataframe(show, use_container_width=True, hide_index=True, height=540)

def main():
    df, gdf = load_data()
    months = sorted(df['month'].unique())
    
    # ── Sidebar ──
    with open("src/visualization/assets/sidebar_logo.html", "r", encoding="utf-8") as f:
        st.sidebar.markdown(f.read(), unsafe_allow_html=True)
    
    st.sidebar.markdown("<div style='height: 48px;'></div>", unsafe_allow_html=True)
    
    month_names_short = {1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun', 
                         7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'}
    selected_month = st.sidebar.selectbox("Period", months, format_func=lambda x: month_names_short.get(x, f"Month {x}"), key="mo")
    diseases = ['All Primary Threats'] + sorted([d for d in df['predicted_disease'].unique() if d != 'None'])
    selected_disease = st.sidebar.selectbox("Classification", diseases, key="ds")
    
    with open("src/visualization/assets/sidebar_divider.html", "r", encoding="utf-8") as f:
        st.sidebar.markdown(f.read(), unsafe_allow_html=True)
    
    # Risk Ring in Sidebar
    mo_df = df[df['month'] == selected_month]
    n_total = len(mo_df)
    n_high = len(mo_df[mo_df['risk_level'] == 'High'])
    n_med = len(mo_df[mo_df['risk_level'] == 'Medium'])
    n_low = len(mo_df[mo_df['risk_level'] == 'Low'])
    circ = 283
    arc_h = n_high / max(n_total, 1) * circ
    arc_m = n_med / max(n_total, 1) * circ
    arc_l = n_low / max(n_total, 1) * circ
    off_m = arc_h
    off_l = arc_h + arc_m
    
    with open("src/visualization/assets/risk_ring.html", "r", encoding="utf-8") as f:
        ring_html = f.read().replace("[[ARC_H]]", f"{arc_h:.1f}").replace("[[CIRC_MINUS_ARC_H]]", f"{circ-arc_h:.1f}").replace("[[ARC_M]]", f"{arc_m:.1f}").replace("[[CIRC_MINUS_ARC_M]]", f"{circ-arc_m:.1f}").replace("[[ARC_L]]", f"{arc_l:.1f}").replace("[[CIRC_MINUS_ARC_L]]", f"{circ-arc_l:.1f}").replace("[[OFF_M]]", f"{off_m:.1f}").replace("[[OFF_L]]", f"{off_l:.1f}").replace("[[N_TOTAL]]", str(n_total)).replace("[[N_HIGH]]", str(n_high)).replace("[[N_MED]]", str(n_med)).replace("[[N_LOW]]", str(n_low)).replace("[[CIRC]]", str(circ))
    st.sidebar.html(ring_html)
    
    # ── Model Performance Metrics (Animated) ──
    st.sidebar.markdown("<div style='height: 32px;'></div>", unsafe_allow_html=True)
    st.sidebar.markdown(f"""
    <style>
        @keyframes metricFadeIn {{ from {{ opacity:0; transform:translateY(8px); }} to {{ opacity:1; transform:translateY(0); }} }}
        @keyframes barFill {{ from {{ width: 0; }} }}
        .perf-card {{ padding: 20px; background: rgba(255,255,255,0.03); border: 1px solid var(--border-color); border-radius: 4px; transition: border-color 0.3s ease; }}
        .perf-card:hover {{ border-color: #8D7A5E; }}
        .perf-item {{ margin-bottom: 16px; animation: metricFadeIn 0.5s ease both; }}
        .perf-item:nth-child(2) {{ animation-delay: 0.1s; }}
        .perf-item:nth-child(3) {{ animation-delay: 0.2s; }}
        .perf-item:nth-child(4) {{ animation-delay: 0.3s; }}
        .perf-item:nth-child(5) {{ animation-delay: 0.4s; }}
        .perf-bar {{ height: 3px; background: var(--border-color); border-radius: 2px; margin-top: 6px; overflow: hidden; }}
        .perf-bar-fill {{ height: 100%; border-radius: 2px; animation: barFill 1.2s cubic-bezier(0.19,1,0.22,1) both; }}
    </style>
    <div class="perf-card">
        <div class="perf-item" style="margin-bottom: 12px;">
            <div style="font-family: 'Inter', sans-serif; font-size: 0.72rem; color: var(--text-label); text-transform: uppercase; letter-spacing: 0.1em;">EpiCast Engine</div>
        </div>
        <div class="perf-item">
            <div style="display: flex; justify-content: space-between; align-items: baseline;">
                <div style="font-family: 'Fraunces', serif; font-size: 1rem; color: var(--text-main);">Accuracy</div>
                <div style="font-family: 'Inter', sans-serif; font-size: 0.85rem; color: #6C7A5D; font-weight: 600;">88.3%</div>
            </div>
            <div class="perf-bar"><div class="perf-bar-fill" style="width: 88.3%; background: linear-gradient(90deg, #6C7A5D, #8D7A5E);"></div></div>
        </div>
        <div class="perf-item">
            <div style="display: flex; justify-content: space-between; align-items: baseline;">
                <div style="font-family: 'Fraunces', serif; font-size: 1rem; color: var(--text-main);">ROC-AUC</div>
                <div style="font-family: 'Inter', sans-serif; font-size: 0.85rem; color: #BD883E; font-weight: 600;">79.1%</div>
            </div>
            <div class="perf-bar"><div class="perf-bar-fill" style="width: 79.1%; background: linear-gradient(90deg, #BD883E, #8D7A5E); animation-delay: 0.2s;"></div></div>
        </div>
        <div class="perf-item">
            <div style="font-family: 'Fraunces', serif; font-size: 1rem; color: var(--text-main);">Architecture</div>
            <div style="font-family: 'Inter', sans-serif; font-size: 0.75rem; color: var(--text-muted); margin-top: 2px;">LSTM (30%) · Transformer (40%) · ML (30%)</div>
        </div>
        <div class="perf-item" style="margin-bottom: 0;">
            <div style="font-family: 'Fraunces', serif; font-size: 1rem; color: var(--text-main);">Coverage</div>
            <div style="font-family: 'Inter', sans-serif; font-size: 0.75rem; color: var(--text-muted); margin-top: 2px;">35 States · 14 Diseases · 808K Samples</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Removed sparkline generation and display from sidebar

    # ── Main Content ──
    current_df = df[df['month'] == selected_month].copy()
    if selected_disease != 'All Primary Threats':
        current_df = current_df[current_df['predicted_disease'] == selected_disease]
    
    nopi = current_df['probability'].mean()
    top_d = current_df[current_df['predicted_disease'] != 'None']['predicted_disease'].mode()
    top_disease = top_d.iloc[0] if len(top_d) > 0 else 'Nominal'
    total_cases = int(current_df['projected_cases'].sum())
    
    render_hero_banner(selected_month, n_high, n_med, n_low, nopi, top_disease, total_cases, n_total)
    
    # ── Situation Indicators ──

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("<div style='padding-right: 40px;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='font-size: 1.2rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--text-label);'>Pressure Index</h4>", unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="number+gauge", value=nopi * 100,
            number={'suffix': '%', 'font': {'size': 64, 'color': th['text_main'], 'family': 'Fraunces'}},
            gauge={'axis': {'range': [0, 100], 'tickcolor': 'rgba(0,0,0,0)'}, 'bar': {'color': th['text_main'], 'thickness': 0.05}, 'bgcolor': 'rgba(0,0,0,0)', 'borderwidth': 0, 'steps': [{'range': [0, 100], 'color': th['border_color']}]}
        ))
        fig_gauge.update_layout(**PLT, height=220)
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with g2:
        st.markdown("<div style='padding-left: 40px;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='font-size: 1.2rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--text-label);'>Risk Distribution</h4>", unsafe_allow_html=True)
        risk_counts = current_df['risk_level'].value_counts()
        d_colors = {'High': th['risk_high'], 'Medium': th['risk_med'], 'Low': th['risk_low']}
        high_count = risk_counts.get('High', 0)
        med_count = risk_counts.get('Medium', 0)
        low_count = risk_counts.get('Low', 0)
        
        fig_donut = go.Figure(go.Pie(
            labels=risk_counts.index, values=risk_counts.values,
            hole=0.9, marker=dict(colors=[d_colors.get(x, th['border_color']) for x in risk_counts.index]),
            textinfo='none', hovertemplate='%{label}: %{value} districts<extra></extra>',
        ))
        
        # Editorial central annotation for a summary view
        fig_donut.add_annotation(
            text=f"<span style='font-family: Fraunces; font-size: 32px; color: {th['text_main']};'>{high_count + med_count}</span><br><span style='font-family: Inter; font-size: 10px; color: {th['text_label']}; text-transform: uppercase; letter-spacing: 0.1em;'>Active Threats</span>",
            showarrow=False, x=0.5, y=0.5
        )
        fig_donut.update_layout(**PLT, height=220, showlegend=False)
        st.plotly_chart(fig_donut, use_container_width=True)
        
        # High-prominence animated risk metrics
        st.markdown(f"""
        <style>
            @keyframes riskCountIn {{ from {{ opacity:0; transform:translateY(10px) scale(0.9); }} to {{ opacity:1; transform:translateY(0) scale(1); }} }}
            @keyframes riskPulse {{ 0%,100%{{box-shadow:0 0 0 0 rgba(175,75,58,0.3)}} 50%{{box-shadow:0 0 0 4px rgba(175,75,58,0)}} }}
            .risk-metric {{ text-align:center; padding:12px 16px; border-radius:4px; transition:transform 0.3s ease, background 0.3s ease; cursor:default; }}
            .risk-metric:hover {{ transform:translateY(-3px); background:rgba(0,0,0,0.02); }}
            .risk-num {{ font-family:'Fraunces',serif; font-size:1.6rem; animation:riskCountIn 0.6s cubic-bezier(0.19,1,0.22,1) both; }}
            .risk-dot {{ width:6px; height:6px; border-radius:50%; display:inline-block; margin-right:4px; vertical-align:middle; }}
        </style>
        <div style="display: flex; justify-content: space-around; margin-top: 0px; padding: 0 20px;">
            <div class="risk-metric">
                <div class="risk-num" style="color:{th['risk_high']}; animation-delay:0s;">{high_count}</div>
                <div style="font-family:'Inter',sans-serif; font-size:0.7rem; color:var(--text-label); text-transform:uppercase; letter-spacing:0.08em; margin-top:4px;">
                    <span class="risk-dot" style="background:{th['risk_high']}; animation:riskPulse 2s ease infinite;"></span> High
                </div>
            </div>
            <div class="risk-metric">
                <div class="risk-num" style="color:{th['risk_med']}; animation-delay:0.1s;">{med_count}</div>
                <div style="font-family:'Inter',sans-serif; font-size:0.7rem; color:var(--text-label); text-transform:uppercase; letter-spacing:0.08em; margin-top:4px;">
                    <span class="risk-dot" style="background:{th['risk_med']};"></span> Elevated
                </div>
            </div>
            <div class="risk-metric">
                <div class="risk-num" style="color:{th['risk_low']}; animation-delay:0.2s;">{low_count}</div>
                <div style="font-family:'Inter',sans-serif; font-size:0.7rem; color:var(--text-label); text-transform:uppercase; letter-spacing:0.08em; margin-top:4px;">
                    <span class="risk-dot" style="background:{th['risk_low']};"></span> Nominal
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    
    # ── Analytical Sections ──
    tab_board, tab_analytics, tab_sim = st.tabs(["Geospatial Heatmap", "Analytical Log", "Projection Models"])
    
    with tab_board:
        m_left, m_right = st.columns([1.6, 1])
        with m_left:
            st.markdown("<h3 style='margin-bottom: 32px;'>Regional Risk Heatmap</h3>", unsafe_allow_html=True)
            map_df = gdf.merge(current_df[['district_id', 'probability', 'risk_level', 'predicted_disease', 'projected_cases']], on='district_id', how='left').dropna(subset=['probability'])
            map_df = map_df.merge(current_df[['district_id', 'state_name', 'district_name']], on='district_id', how='left')
            m = folium.Map(location=[22.5, 82.0], zoom_start=5, tiles=th['map_tiles'], control_scale=True, prefer_canvas=True)
            def sf(feature):
                r = feature['properties'].get('risk_level', 'Low')
                c = th['risk_high'] if r == 'High' else th['risk_med'] if r == 'Medium' else th['risk_low']
                return {'fillColor': c, 'color': 'white', 'weight': 0.3, 'fillOpacity': 0.7, 'opacity': 0.2}
            
            with open("src/visualization/assets/tooltip_style.css", "r", encoding="utf-8") as f:
                tooltip_css = f.read().strip()
                
            folium.GeoJson(json.loads(map_df.to_json()), style_function=sf, tooltip=folium.GeoJsonTooltip(
                fields=['state_name', 'district_name', 'predicted_disease', 'projected_cases', 'risk_level'],
                aliases=['State:', 'District:', 'Threat:', 'Cases:', 'Risk:'], style=tooltip_css
            )).add_to(m)
            
            st_folium(m, width=None, height=600, use_container_width=True)

        with m_right:
            st.markdown("<div style='padding-left: 40px;'>", unsafe_allow_html=True)
            st.markdown("<h4 style='text-transform: uppercase; letter-spacing: 0.1em; font-size: 0.9rem; color: var(--text-label); margin-bottom: 16px;'>AI Intelligence Briefing</h4>", unsafe_allow_html=True)
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key: st.warning("Intelligence API offline.")
            else:
                # Pick the top threat from each unique state for geographic diversity
                current_df['risk_rank'] = current_df['risk_level'].map({'High': 3, 'Medium': 2, 'Low': 1})
                threats_df = current_df[current_df['predicted_disease'] != 'None'].copy()
                if threats_df.empty:
                    threats_df = current_df.copy()
                
                # Get top-1 district per state, then rank states
                top_per_state = threats_df.sort_values(by=['risk_rank', 'probability'], ascending=[False, False]).drop_duplicates(subset='state_name', keep='first')
                top_per_state = top_per_state.sort_values(by=['risk_rank', 'probability'], ascending=[False, False]).head(5)
                
                # Primary target (top overall)
                tr = top_per_state.iloc[0]
                with open("src/visualization/assets/ai_target.html", "r", encoding="utf-8") as f:
                    st.markdown(f.read().replace("[[DISTRICT_NAME]]", str(tr['district_name'])).replace("[[STATE_NAME]]", str(tr['state_name'])).replace("[[DISEASE]]", str(tr['predicted_disease'])).replace("[[CASES]]", f"{int(tr['projected_cases']):,}").replace("[[PROB]]", f"{tr['probability']:.1%}"), unsafe_allow_html=True)
                
                # Show additional hotspots from other states
                if len(top_per_state) > 1:
                    st.markdown("<div style='font-family: Inter, sans-serif; font-size: 0.72rem; color: var(--text-label); text-transform: uppercase; letter-spacing: 0.1em; margin: 16px 0 8px 0;'>Other Active Hotspots</div>", unsafe_allow_html=True)
                    risk_colors = {'High': th['risk_high'], 'Medium': th['risk_med'], 'Low': th['risk_low']}
                    for _, row in top_per_state.iloc[1:].iterrows():
                        rc = risk_colors.get(row['risk_level'], th['risk_low'])
                        st.markdown(f"""
                        <div style="display: flex; align-items: center; padding: 8px 0; border-bottom: 1px solid var(--border-color);">
                            <div style="width: 8px; height: 8px; border-radius: 50%; background: {rc}; margin-right: 12px; flex-shrink: 0;"></div>
                            <div style="flex: 1;">
                                <div style="font-family: 'Fraunces', serif; font-size: 0.95rem; color: var(--text-main);">{row['district_name']}, {row['state_name']}</div>
                                <div style="font-family: 'Inter', sans-serif; font-size: 0.75rem; color: var(--text-muted);">{row['predicted_disease']} · {int(row['projected_cases']):,} cases · {row['probability']:.1%}</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                
                if st.button("Generate Tactical Briefing", type="secondary", use_container_width=True):
                    if not GROQ_AVAILABLE:
                        st.markdown("<div style='color: var(--risk_high); padding: 24px;'>AI features unavailable. Install groq package to enable.</div>", unsafe_allow_html=True)
                    else:
                        client = Groq(api_key=api_key)
                        with st.spinner("Compiling narrative briefing..."):
                            try:
                                # Build a multi-region prompt for diversity
                                regions_summary = "; ".join([f"{r['district_name']}, {r['state_name']} ({r['predicted_disease']}, {int(r['projected_cases'])} cases)" for _, r in top_per_state.iterrows()])
                                prompt = f"Act as Chief Epidemiologist using the Hybrid ML+DL Ensemble (LSTM + Transformer). Multi-region threat assessment across India: {regions_summary}. Write 4 concise, high-level tactical recommendations covering these diverse regions in an editorial tone."
                                resp = client.chat.completions.create(
                                    model="llama-3.3-70b-versatile",
                                    messages=[{"role": "user", "content": prompt}],
                                    temperature=0.7,
                                    max_tokens=1024
                                )
                                result_text = resp.choices[0].message.content
                                st.markdown(f"<div style='font-family: \"Fraunces\", serif; font-size: 1.1rem; line-height: 1.7; padding: 24px; border-left: 2px solid var(--text-label); color: var(--text-main);'>{result_text}</div>", unsafe_allow_html=True)
                            except Exception as e:
                                if "429" in str(e) or "rate_limit" in str(e).lower():
                                    st.markdown("<div style='font-family: \"Fraunces\", serif; font-size: 1.1rem; line-height: 1.7; padding: 24px; border-left: 2px solid var(--risk_high); color: var(--risk_high);'>Intelligence bandwidth exceeded. Please consult regional direct logs or retry in a few moments.</div>", unsafe_allow_html=True)
                                else:
                                    st.markdown(f"<div style='color: var(--risk_high); padding: 24px;'>Intelligence systems currently unavailable: {str(e)}</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    with tab_analytics:
        # ── KPI Summary Strip ──
        active_threats = len(current_df[current_df['risk_level'].isin(['High', 'Medium'])])
        unique_diseases = current_df[current_df['predicted_disease'] != 'None']['predicted_disease'].nunique()
        affected_states = current_df[current_df['risk_level'].isin(['High', 'Medium'])]['state_name'].nunique()
        avg_cases = int(current_df[current_df['projected_cases'] > 0]['projected_cases'].mean()) if len(current_df[current_df['projected_cases'] > 0]) > 0 else 0
        
        st.markdown(f"""
        <style>
            @keyframes kpiSlide {{ from {{ opacity:0; transform:translateY(16px); }} to {{ opacity:1; transform:translateY(0); }} }}
            .kpi-strip {{ display:flex; gap:0; margin-bottom:40px; border:1px solid var(--border-color); border-radius:4px; overflow:hidden; }}
            .kpi-card {{ flex:1; padding:24px 20px; border-right:1px solid var(--border-color); text-align:center; transition:background 0.3s ease; animation:kpiSlide 0.6s cubic-bezier(0.19,1,0.22,1) both; }}
            .kpi-card:last-child {{ border-right:none; }}
            .kpi-card:hover {{ background:rgba(141,122,94,0.04); }}
            .kpi-val {{ font-family:'Fraunces',serif; font-size:2rem; color:var(--text-main); line-height:1; }}
            .kpi-label {{ font-family:'Inter',sans-serif; font-size:0.68rem; color:var(--text-label); text-transform:uppercase; letter-spacing:0.12em; margin-top:8px; }}
            .kpi-card:nth-child(1) {{ animation-delay:0s; }}
            .kpi-card:nth-child(2) {{ animation-delay:0.08s; }}
            .kpi-card:nth-child(3) {{ animation-delay:0.16s; }}
            .kpi-card:nth-child(4) {{ animation-delay:0.24s; }}
            .kpi-card:nth-child(5) {{ animation-delay:0.32s; }}
        </style>
        <div class="kpi-strip">
            <div class="kpi-card"><div class="kpi-val" style="color:{th['risk_high']}">{n_high}</div><div class="kpi-label">Critical Zones</div></div>
            <div class="kpi-card"><div class="kpi-val" style="color:{th['risk_med']}">{active_threats}</div><div class="kpi-label">Active Threats</div></div>
            <div class="kpi-card"><div class="kpi-val">{unique_diseases}</div><div class="kpi-label">Disease Types</div></div>
            <div class="kpi-card"><div class="kpi-val">{affected_states}</div><div class="kpi-label">States Affected</div></div>
            <div class="kpi-card"><div class="kpi-val">{avg_cases:,}</div><div class="kpi-label">Avg. Cases/District</div></div>
        </div>
        """, unsafe_allow_html=True)
        
        # ── Enhanced Threat Board ──
        render_threat_board(current_df)
        st.markdown("<hr>", unsafe_allow_html=True)
        
        # ── Intelligence Cockpit ──
        st.markdown("<h3 style='margin-bottom: 48px;'>Intelligence Cockpit</h3>", unsafe_allow_html=True)
        
        # Row 1: Regional Density + Threat Classification
        a1, a2 = st.columns(2)
        with a1:
            st.markdown("<h4 style='margin-bottom: 24px;'>Regional Threat Density</h4>", unsafe_allow_html=True)
            state_risks = current_df[current_df['risk_level'].isin(['High', 'Medium'])].groupby(['state_name', 'risk_level']).size().unstack(fill_value=0).reset_index()
            if not state_risks.empty:
                all_states = pd.DataFrame({'state_name': current_df['state_name'].unique()})
                state_risks = all_states.merge(state_risks, on='state_name', how='left').fillna(0)
                state_risks['Total'] = state_risks.get('High', 0) + state_risks.get('Medium', 0)
                state_risks = state_risks.sort_values(by='Total', ascending=True).tail(10)
                fig_state = go.Figure()
                if 'Medium' in state_risks.columns:
                    fig_state.add_trace(go.Bar(y=state_risks['state_name'], x=state_risks['Medium'], name='Elevated', orientation='h',
                        marker=dict(color=th['risk_med'], line=dict(width=0)),
                        hovertemplate='<b>%{y}</b><br>Elevated: %{x} districts<extra></extra>'))
                if 'High' in state_risks.columns:
                    fig_state.add_trace(go.Bar(y=state_risks['state_name'], x=state_risks['High'], name='Critical', orientation='h',
                        marker=dict(color=th['risk_high'], line=dict(width=0)),
                        hovertemplate='<b>%{y}</b><br>Critical: %{x} districts<extra></extra>'))
                fig_state.update_layout(**PLT, barmode='stack', height=400, showlegend=True,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)))
                fig_state.update_traces(marker_cornerradius=3)
                st.plotly_chart(fig_state, use_container_width=True)
            else:
                st.markdown("<p style='color: var(--text-muted);'>No active threats detected.</p>", unsafe_allow_html=True)

        with a2:
            st.markdown("<h4 style='margin-bottom: 24px;'>Threat Classification</h4>", unsafe_allow_html=True)
            dc = current_df[current_df['predicted_disease'] != 'None']['predicted_disease'].value_counts().head(8).reset_index()
            dc.columns = ['Disease', 'Count']
            dc['Emoji'] = dc['Disease'].map(DISEASE_EMOJI).fillna('🔬')
            dc['Label'] = dc['Emoji'] + ' ' + dc['Disease']
            disease_colors = [th['risk_high'], th['risk_med'], '#8D7A5E', th['text_main'], '#6C7A5D', '#A0876A', '#C4A97D', '#7A8B6C']
            fig_d = go.Figure(go.Bar(
                x=dc['Count'], y=dc['Label'], orientation='h', text=dc['Count'], textposition='outside',
                marker=dict(color=disease_colors[:len(dc)], line=dict(width=0)),
                hovertemplate='<b>%{y}</b><br>Districts: %{x}<extra></extra>'
            ))
            fig_d.update_layout(**PLT, height=400, showlegend=False)
            fig_d.update_traces(marker_cornerradius=3, textfont=dict(family='Inter', size=11, color=th['text_muted']))
            fig_d.update_yaxes(autorange='reversed')
            st.plotly_chart(fig_d, use_container_width=True)

        st.markdown("<div style='height: 48px;'></div>", unsafe_allow_html=True)
        
        # Row 2: Temporal Threat + Pressure Trajectory
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("<h4 style='margin-bottom: 24px;'>Temporal Threat Horizon</h4>", unsafe_allow_html=True)
            top_diseases = df[df['predicted_disease'] != 'None'].groupby('predicted_disease')['projected_cases'].sum().nlargest(4).index.tolist()
            horizon_df = df[df['predicted_disease'].isin(top_diseases)].groupby(['month', 'predicted_disease'])['projected_cases'].sum().reset_index()
            fig_h = go.Figure()
            h_colors = [th['risk_high'], th['risk_med'], '#8D7A5E', th['text_main']]
            h_fills = ['rgba(175,75,58,0.08)', 'rgba(189,136,62,0.08)', 'rgba(141,122,94,0.08)', 'rgba(51,51,51,0.05)']
            for i, disease in enumerate(top_diseases):
                d_data = horizon_df[horizon_df['predicted_disease'] == disease].sort_values('month')
                fig_h.add_trace(go.Scatter(
                    x=d_data['month'], y=d_data['projected_cases'],
                    mode='lines+markers', name=disease,
                    line=dict(width=2.5, color=h_colors[i % 4], shape='spline'),
                    marker=dict(size=6, color=h_colors[i % 4], line=dict(width=1, color='white')),
                    fill='tozeroy', fillcolor=h_fills[i % 4],
                    hovertemplate='<b>%{fullData.name}</b><br>Month %{x}: %{y:,} cases<extra></extra>'
                ))
            fig_h.add_vrect(x0=selected_month-0.3, x1=selected_month+0.3,
                fillcolor="rgba(141,122,94,0.1)", line_width=0,
                annotation_text="Selected", annotation_position="top")
            fig_h.update_layout(**PLT, height=400, showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1, font=dict(size=9)),
                hovermode='x unified')
            fig_h.update_xaxes(tickvals=list(range(1, 13)), ticktext=['J','F','M','A','M','J','J','A','S','O','N','D'])
            st.plotly_chart(fig_h, use_container_width=True)

        with t2:
            st.markdown("<h4 style='margin-bottom: 24px;'>Pressure Index Trajectory</h4>", unsafe_allow_html=True)
            wn = df.groupby('month').agg(nopi=('probability', 'mean'), cases=('projected_cases', 'sum')).reset_index()
            fig_n = go.Figure()
            fig_n.add_trace(go.Scatter(
                x=wn['month'], y=wn['nopi'], mode='lines+markers',
                line=dict(color=th['nopi_line'], width=2.5, shape='spline'),
                marker=dict(
                    size=[14 if m == selected_month else 7 for m in wn['month']],
                    color=th['nopi_line'], line=dict(width=2, color='white'),
                    symbol=['diamond' if m == selected_month else 'circle' for m in wn['month']]),
                fill='tozeroy', fillcolor=th['nopi_fill'],
                hovertemplate='Month %{x}<br>Pressure: %{y:.1%}<extra></extra>'
            ))
            fig_n.add_vline(x=selected_month, line_dash='dot', line_color=th['nopi_vline'], line_width=1.5)
            peak_month = wn.loc[wn['nopi'].idxmax()]
            fig_n.add_annotation(x=peak_month['month'], y=peak_month['nopi'],
                text=f"Peak: {peak_month['nopi']:.1%}", showarrow=True, arrowhead=2, arrowsize=0.8,
                font=dict(size=10, color=th['risk_high'], family='Inter'), arrowcolor=th['risk_high'],
                ax=20, ay=-30)
            fig_n.update_layout(**PLT, height=400, yaxis_tickformat='.0%', showlegend=False)
            fig_n.update_xaxes(tickvals=list(range(1, 13)), ticktext=['J','F','M','A','M','J','J','A','S','O','N','D'])
            st.plotly_chart(fig_n, use_container_width=True)
        
        st.markdown("<div style='height: 48px;'></div>", unsafe_allow_html=True)
        
        # Row 3: Disease Burden Stacked Area + Risk Scatter Bubble
        r1, r2 = st.columns(2)
        with r1:
            st.markdown("<h4 style='margin-bottom: 24px;'>Disease Burden Over Time</h4>", unsafe_allow_html=True)
            top5 = df[df['predicted_disease'] != 'None'].groupby('predicted_disease')['projected_cases'].sum().nlargest(5).index.tolist()
            burden_df = df[df['predicted_disease'].isin(top5)].groupby(['month', 'predicted_disease'])['projected_cases'].sum().reset_index()
            burden_pivot = burden_df.pivot_table(index='month', columns='predicted_disease', values='projected_cases', fill_value=0)
            burden_colors = ['#AF4B3A', '#BD883E', '#8D7A5E', '#6C7A5D', '#A0876A']
            burden_fills = ['rgba(175,75,58,0.55)', 'rgba(189,136,62,0.55)', 'rgba(141,122,94,0.55)', 'rgba(108,122,93,0.55)', 'rgba(160,135,106,0.55)']
            fig_burden = go.Figure()
            for i, disease in enumerate(top5):
                if disease in burden_pivot.columns:
                    fig_burden.add_trace(go.Scatter(
                        x=burden_pivot.index, y=burden_pivot[disease],
                        mode='lines', name=disease, stackgroup='one',
                        line=dict(width=0.5, color=burden_colors[i % 5]),
                        fillcolor=burden_fills[i % 5],
                        hovertemplate='<b>%{fullData.name}</b><br>%{y:,} cases<extra></extra>'
                    ))
            fig_burden.update_layout(**PLT, height=400, showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1, font=dict(size=9)),
                hovermode='x unified')
            fig_burden.update_xaxes(tickvals=list(range(1, 13)), ticktext=['J','F','M','A','M','J','J','A','S','O','N','D'])
            st.plotly_chart(fig_burden, use_container_width=True)
        
        with r2:
            st.markdown("<h4 style='margin-bottom: 24px;'>Risk vs. Case Volume</h4>", unsafe_allow_html=True)
            scatter_df = current_df[(current_df['projected_cases'] > 0) & (current_df['predicted_disease'] != 'None')].copy()
            if not scatter_df.empty:
                scatter_df['risk_color'] = scatter_df['risk_level'].map({'High': th['risk_high'], 'Medium': th['risk_med'], 'Low': th['risk_low']})
                fig_scatter = go.Figure(go.Scatter(
                    x=scatter_df['probability'], y=scatter_df['projected_cases'],
                    mode='markers', text=scatter_df['district_name'],
                    marker=dict(
                        size=np.clip(scatter_df['projected_cases'] / scatter_df['projected_cases'].max() * 30 + 5, 5, 35),
                        color=scatter_df['risk_color'], opacity=0.7,
                        line=dict(width=1, color='white')
                    ),
                    hovertemplate='<b>%{text}</b><br>Probability: %{x:.1%}<br>Cases: %{y:,}<extra></extra>'
                ))
                fig_scatter.update_layout(**PLT, height=400, showlegend=False,
                    xaxis_title='Outbreak Probability', yaxis_title='Projected Cases',
                    xaxis_tickformat='.0%')
                # Add quadrant lines
                fig_scatter.add_hline(y=scatter_df['projected_cases'].median(), line_dash='dot', line_color='rgba(141,122,94,0.3)', line_width=1)
                fig_scatter.add_vline(x=scatter_df['probability'].median(), line_dash='dot', line_color='rgba(141,122,94,0.3)', line_width=1)
                st.plotly_chart(fig_scatter, use_container_width=True)
            else:
                st.markdown("<p style='color: var(--text-muted);'>No outbreak data for scatter analysis.</p>", unsafe_allow_html=True)
        
        st.markdown("<div style='height: 48px;'></div>", unsafe_allow_html=True)
        
        # Row 4: State-Disease Treemap
        st.markdown("<h4 style='margin-bottom: 24px;'>State-Disease Distribution Map</h4>", unsafe_allow_html=True)
        tree_df = current_df[(current_df['predicted_disease'] != 'None') & (current_df['projected_cases'] > 0)].copy()
        if not tree_df.empty:
            tree_agg = tree_df.groupby(['state_name', 'predicted_disease']).agg(
                cases=('projected_cases', 'sum'), count=('district_id', 'count')
            ).reset_index()
            tree_agg = tree_agg.sort_values('cases', ascending=False).head(40)
            fig_tree = px.treemap(tree_agg, path=['state_name', 'predicted_disease'], values='cases',
                color='cases', color_continuous_scale=[[0, '#6C7A5D'], [0.4, '#BD883E'], [1.0, '#AF4B3A']],
                hover_data={'count': True})
            fig_tree.update_layout(**PLT, height=450, coloraxis_showscale=False)
            fig_tree.update_traces(
                textfont=dict(family='Inter', size=12),
                hovertemplate='<b>%{label}</b><br>Cases: %{value:,}<br>Districts: %{customdata[0]}<extra></extra>',
                marker=dict(cornerradius=4)
            )
            st.plotly_chart(fig_tree, use_container_width=True)
        else:
            st.markdown("<p style='color: var(--text-muted);'>No outbreak data for treemap.</p>", unsafe_allow_html=True)



    with tab_sim:
        st.markdown("<h3 style='margin-bottom: 24px;'>Climate Counterfactuals</h3>", unsafe_allow_html=True)
        st.markdown("<p style='color: var(--text-muted); margin-bottom: 40px;'>Adjusting environmental variables to project potential scenario shifts.</p>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1: rain = st.slider("Rainfall Anomaly (%)", -50, 150, 0, 10)
        with c2: temp = st.slider("Temperature Shock (°C)", -3.0, 5.0, 0.0, 0.5)
        mult = 1.0 + rain / 200.0 + temp / 10.0
        current_df['sim_prob'] = np.clip(current_df['probability'] * mult, 0, 1)
        ns = current_df['sim_prob'].mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Sim. Pressure", f"{ns:.1%}", delta=f"{(ns-nopi):.1%}" if (rain or temp) else None)
        m2.metric("Critical Projections", len(current_df[current_df['sim_prob'] >= 0.6]))
        m3.metric("Watch Threshold", len(current_df[(current_df['sim_prob'] >= 0.3) & (current_df['sim_prob'] < 0.6)]))
    
    st.markdown("<div style='height: 120px;'></div>", unsafe_allow_html=True)
    with open("src/visualization/assets/footer.html", "r", encoding="utf-8") as f:
        st.markdown(f.read().replace("[[TRAIN_END]]", str(cfg.TRAIN_END_YEAR)).replace("[[TARGET_YEAR]]", str(cfg.TARGET_FORECAST_YEAR)).replace("[[WEEKS]]", str(cfg.FORECAST_WEEKS)), unsafe_allow_html=True)

if __name__ == "__main__":
    main()
