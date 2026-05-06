import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.graph_objects as go
from datetime import datetime

# 1. Page Config & Custom Aesthetic (Sky Blue Sidebar)
st.set_page_config(page_title="Industrial Sentinel", layout="wide")

st.markdown("""
    <style>
    /* Main background */
    .stApp {
        background-color: #F8FAFC;
    }
    /* Sidebar styling - Updated to Sky Blue */
    section[data-testid="stSidebar"] {
        background-color: #F2D7D5  !important; 
    }
    /* Make sidebar text black for better contrast on blue */
    section[data-testid="stSidebar"] .stText, 
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1 {
        color: #000000 !important;
    }
    /* Metric Card styling */
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        color: #1E293B;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Sidebar - Input Panel
# Updated to a Black Box/Machine Icon
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3067/3067451.png", width=80)
st.sidebar.title("Control Center")


# 2. Asset Loading
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model('pdm_model.h5')
    scaler = joblib.load('scaler.joblib')
    return model, scaler

model, scaler = load_assets()

# 3. Sidebar - Input Panel
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3639/3639311.png", width=80)
st.sidebar.title("Sensor Control")

air_temp = st.sidebar.slider('🌡️ Air Temp [K]', 295.0, 310.0, 300.0)
proc_temp = st.sidebar.slider('🔥 Process Temp [K]', 300.0, 315.0, 310.0)
speed = st.sidebar.slider('🔄 Speed [rpm]', 1000, 3000, 1500)
torque = st.sidebar.slider('🦾 Torque [Nm]', 3.0, 80.0, 40.0)
wear = st.sidebar.slider('⏳ Tool Wear [min]', 0, 250, 100)

# 4. Data Processing & Prediction
input_data = pd.DataFrame([[1, air_temp, proc_temp, speed, torque, wear]], 
                          columns=['Type', 'Air temperature [K]', 'Process temperature [K]', 
                                   'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'])

input_scaled = scaler.transform(input_data)
input_reshaped = input_scaled.reshape((1, 1, input_scaled.shape[1]))
prediction = model.predict(input_reshaped)
prob = float(prediction[0][0])
health_score = (1 - prob) * 100

# 5. Dashboard Layout
st.title("🛡️ Industrial Sentinel Dashboard")
st.markdown("Real-time AI monitoring for automated production lines.")

# Row 1: Metrics
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("System Health", f"{health_score:.1f}%", delta=None)
with m2:
    st.metric("Availability", "98.4%", delta="0.2%")
with m3:
    st.metric("Total Assets", "12 Active")
with m4:
    status = "CRITICAL" if prob > 0.5 else "OPTIMAL"
    st.metric("Status", status)

st.divider()

# Row 2: Charts
col_left, col_right = st.columns([1, 1])

with col_left:
    # Health Gauge Chart (Inspo: Center Gauge)
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = health_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Machine Reliability Score", 'font': {'size': 20}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#2F3632"},
            'bar': {'color': "#1CA753" if health_score > 70 else "#B8211C"}, # Sage if healthy
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#290B4F",
            'steps': [
                {'range': [0, 30], 'color': '#F2D7D5'},
                {'range': [30, 70], 'color': '#FCF3CF'},
                {'range': [70, 100], 'color': '#E9F7EF'}]
        }
    ))
    fig_gauge.update_layout(height=350, margin=dict(t=50, b=0, l=20, r=20), paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_right:
    # Trend Chart (Inspo: Temperature Trend)
    # Simulating a trend based on current input
    chart_data = pd.DataFrame({
        'Cycles': np.arange(10),
        'Temp Trend': np.random.normal(proc_temp, 0.5, 10)
    })
    
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(x=chart_data['Cycles'], y=chart_data['Temp Trend'], 
                                   mode='lines+markers', line=dict(color="#2694D4", width=3),
                                   fill='tozeroy', fillcolor='rgba(178, 172, 136, 0.2)'))
    
    fig_trend.update_layout(title="Process Temperature Trend (Live)",
                            xaxis_title="Timeline (Last 10 Cycles)",
                            yaxis_title="Temperature [K]",
                            height=350, margin=dict(t=50, b=0, l=20, r=20),
                            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_trend, use_container_width=True)

# Row 3: Actionable Analysis
st.subheader("Analysis & Recommendations")
if prob > 0.5:
    st.error(f"🚨 **DANGER DETECTED:** Failure Probability is {prob*100:.1f}%.")
    st.markdown("---")
    st.write("**Action Plan:** AI detected patterns matching mechanical strain. Emergency shutdown recommended for Tool Wear inspection.")
else:
    st.success(f"🟢 **SYSTEM STABLE:** Current Health at {health_score:.1f}%.")
    st.write("**Action Plan:** No immediate action required. Next scheduled maintenance in 142 operating hours.")