# EpiCast: Epidemiological Forecasting Engine

**EpiCast** is an advanced intelligence dashboard for epidemiological surveillance and outbreak forecasting across Indian districts. Powered by a hybrid ML+DL ensemble (Transformer + LSTM models) and large-language model (LLM) analytical reasoning, EpiCast processes historical Integrated Disease Surveillance Programme (IDSP) data to predict, map, and analyze disease threats proactively.

---

## 🌟 Key Features

* **Advanced Hybrid Ensemble Modeling**: Leverages deep learning (Transformer + LSTM) and machine learning to achieve high-accuracy disease outbreak forecasting based on seasonal, geographical, and historical trends.
* **Geospatial Intelligence Map**: Real-time rendering of active threat vectors across all 600+ Indian districts using responsive Folium mapping. Includes district-level probability indicators, exact projected case counts, and threat rankings.
* **Llama 3.3 Tactical Briefing**: Integrates Groq’s high-speed API to power the "Chief Epidemiologist" AI layer. Generates dynamic, multi-region narrative briefings, summarizing the highest-priority threats with actionable, strategic language.
* **Rich Visual Analytics**:
  * **KPI Summary Strip**: Smoothly animated cards providing quick insights into Critical Zones, Active Threats, and average cases.
  * **Disease Burden Horizons**: Stacked area charts to monitor projected cases across the calendar year.
  * **Pressure Index Trajectory**: Interactive trend lines visualizing the national epidemiological pressure index.
  * **State-Disease Treemaps & Risk Bubbles**: High-density interactive Plotly charts for deep-dive regional analysis.
* **Earthy & Minimalist Design System**: Uses a custom CSS engine (`light_theme.css`) to enforce a cohesive, professional aesthetic heavily focused on data visibility and premium motion design.

---

## 🛠️ Technology Stack

* **Frontend / UI**: [Streamlit](https://streamlit.io/), HTML5, Vanilla CSS Keyframes
* **Geospatial & Charts**: Folium, Plotly, Streamlit Folium
* **Data Processing & ML**: Pandas, NumPy, Scikit-Learn, PyTorch (Transformers/LSTM)
* **LLM Intelligence**: Groq API (`llama-3.3-70b-versatile`)

---

## 🚀 Quick Start

### 1. Prerequisites
Ensure you have Python 3.9+ installed. The environment requires a combination of data science, geospatial, and machine learning packages.

### 2. Installation
Clone the repository and install the requirements:
```bash
pip install -r requirements.txt
```

### 3. Environment Variables
EpiCast's AI Intelligence Briefing requires a Groq API key.
Create a `.env` file in the root directory:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Running the Dashboard
Start the Streamlit application:
```bash
streamlit run src/visualization/app.py
```
The dashboard will auto-open at `http://localhost:8501`.

---

## 📂 Project Structure

```text
EpiCast/
├── data/
│   └── processed/                # Pre-computed 2026 outbreak prediction data
├── idsp/                         # Core IDSP data extraction & wrangling scripts
├── src/
│   ├── data_engineering/         # Pipelines for building spatial/weather/disease panels
│   ├── modeling/                 # ML/DL Training scripts (LSTM, Transformers, Ensemble)
│   └── visualization/
│       ├── app.py                # Main Streamlit Dashboard Application
│       └── assets/               # CSS themes, HTML components, SVGs, and layout templates
├── .env                          # Local environment variables (API keys)
└── requirements.txt              # Project dependencies
```

---

## 📊 Dashboard Modules

1. **Geospatial Heatmap**: Visualizes the density and severity of the outbreaks on a map. Filter by month using the sidebar slider.
2. **Analytical Log**: A deep dive into the numbers. View the Threat Board table, regional density, classification charts, and the Temporal Threat Horizon.
3. **Projection Models**: Adjust environmental counterfactuals (e.g., rainfall anomaly or temperature shock) to see real-time simulated changes in outbreak probability.

---

> **Note**: This dashboard currently uses pre-simulated 2026 data injected based on accurate seasonal trends for presentation purposes.
