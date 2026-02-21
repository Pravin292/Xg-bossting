import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# --- CONFIGURATION & ASSETS ---
st.set_page_config(
    page_title="Milk Quality Elite | XG-Boost",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Model and Metadata
@st.cache_resource
def load_assets():
    model = joblib.load("milk_model.pkl")
    le = joblib.load("label_encoder.pkl")
    with open("model_meta.json", "r") as f:
        meta = json.load(f)
    return model, le, meta

try:
    model, le, meta = load_assets()
except Exception as e:
    st.error(f"Error loading assets: {e}")
    st.stop()

# Custom CSS for Elite Luxury Aesthetic
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Inter:wght@300;400;600&display=swap');

    :root {
        --primary: #00f2ff;
        --secondary: #7000ff;
        --bg: #0a0a12;
        --card-bg: rgba(20, 20, 35, 0.7);
        --glass: rgba(255, 255, 255, 0.05);
        --accent: #ff00c8;
    }

    .main {
        background: linear-gradient(135deg, #0a0a12 0%, #1a1a2e 100%);
        color: white;
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stSidebar"] {
        background: rgba(10, 10, 18, 0.95);
        border-right: 1px solid var(--glass);
    }

    .stButton>button {
        background: linear-gradient(90deg, var(--primary), var(--secondary));
        color: white;
        border: none;
        border-radius: 12px;
        padding: 1rem 2rem;
        font-family: 'Orbitron', sans-serif;
        font-weight: bold;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        text-transform: uppercase;
        letter-spacing: 2px;
        width: 100%;
        box-shadow: 0 4px 15px rgba(0, 242, 255, 0.3);
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(112, 0, 255, 0.5);
        color: white;
    }

    .glass-card {
        background: var(--card-bg);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2rem;
        border: 1px solid var(--glass);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 2rem;
    }

    .metric-value {
        font-family: 'Orbitron', sans-serif;
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, var(--primary), var(--secondary));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif;
        text-transform: uppercase;
        letter-spacing: 3px;
    }

    .highlight {
        color: var(--primary);
        font-weight: bold;
    }
    
    /* Input Styling */
    .stNumberInput input {
        background: rgba(255, 255, 255, 0.05) !important;
        color: white !important;
        border: 1px solid var(--glass) !important;
        border-radius: 10px !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3305/3305803.png", width=80)
    st.title("Settings")
    st.markdown("---")
    st.info("System optimized for high-precision classification.")
    
    st.subheader("Model Status")
    st.success(f"Accuracy: {meta['accuracy']*100:.2f}%")
    st.markdown(f"**Last Sync:** {datetime.now().strftime('%H:%M:%S')}")

# --- MAIN INTERFACE ---
st.markdown('<h1 style="text-align: center; margin-bottom: 2rem;">🥛 Milk Quality <span class="highlight">Elite</span></h1>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📊 Analysis Core")
    
    # Inputs based on features: ph, temperature, taste, odor, fat, turbidity, colour
    ph = st.number_input("pH Level", value=6.6, step=0.1, help="Acidity/Basicity of the milk")
    temp = st.number_input("Temperature", value=35, step=1, help="Current temperature in Celsius")
    
    c1, c2 = st.columns(2)
    with c1:
        taste = st.selectbox("Taste", options=[0, 1], format_func=lambda x: "Good" if x == 1 else "Poor")
        odor = st.selectbox("Odor", options=[0, 1], format_func=lambda x: "Good" if x == 1 else "Poor")
    with c2:
        fat = st.selectbox("Fat Content", options=[0, 1], format_func=lambda x: "High" if x == 1 else "Low")
        turbidity = st.selectbox("Turbidity", options=[0, 1], format_func=lambda x: "High" if x == 1 else "Low")
        
    colour = st.number_input("Colour (Reflectance)", value=255, min_value=240, max_value=255, help="Reflectance value (240-255)")
    
    predict_btn = st.button("RUN PREDICTION ENGINE")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    if predict_btn:
        # Prepare data
        input_data = pd.DataFrame([[ph, temp, taste, odor, fat, turbidity, colour]], 
                                columns=meta['feature_names'])
        
        # Prediction
        prediction_idx = model.predict(input_data)[0]
        prediction_label = le.inverse_transform([prediction_idx])[0]
        probs = model.predict_proba(input_data)[0]
        
        # UI Feedback
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🎯 Classification Result")
        
        color_map = {"high": "#00f2ff", "medium": "#ffea00", "low": "#ff00c8"}
        result_color = color_map.get(prediction_label.lower(), "#ffffff")
        
        st.markdown(f"""
            <div style="text-align: center; padding: 1rem;">
                <p style="font-size: 1.2rem; opacity: 0.8;">PREDICTED QUALITY GRADE</p>
                <p style="font-size: 4rem; font-weight: bold; font-family: 'Orbitron'; color: {result_color}; text-shadow: 0 0 20px {result_color}55;">
                    {prediction_label.upper()}
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        # Radar Chart for Feature Influences
        st.markdown("#### Feature Distribution")
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=[ph/10, temp/100, taste, odor, fat, turbidity, (colour-240)/15],
            theta=['pH (norm)', 'Temp (norm)', 'Taste', 'Odor', 'Fat', 'Turbidity', 'Colour (norm)'],
            fill='toself',
            marker=dict(color=result_color)
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=False, range=[0, 1])),
            showlegend=False,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color="white"),
            margin=dict(l=20, r=20, t=20, b=20),
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="glass-card" style="height: 100%; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;">', unsafe_allow_html=True)
        st.markdown("""
            <h2 style="opacity: 0.5;">READY FOR ANALYSIS</h2>
            <p style="opacity: 0.3;">Input parameters and execute the XG-Boost engine to begin classification</p>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# Performance Metrics Section
st.markdown("---")
st.subheader("📈 Model Architecture")
cols = st.columns(3)
with cols[0]:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.caption("ALGORITHM")
    st.markdown('<p class="metric-value">XGBoost</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
with cols[1]:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.caption("TRAINING SAMPLES")
    st.markdown('<p class="metric-value">1,059</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
with cols[2]:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.caption("PRECISION RANK")
    st.markdown('<p class="metric-value">S-TIER</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
