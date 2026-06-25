"""
Simple Streamlit Dashboard for AIPMS
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="AIPMS Dashboard", layout="wide")

st.title("⚡ AI-Driven Power Management System")
st.markdown("---")

# Load model
@st.cache_resource
def load_model():
    try:
        return joblib.load('model.pkl')
    except:
        return None

model = load_model()

# Sidebar
with st.sidebar:
    st.header("⚙️ System Inputs")
    cpu = st.slider("CPU Utilization (%)", 0, 100, 50)
    temp = st.slider("Temperature (°C)", 15, 40, 25)
    memory = st.slider("Memory Usage (%)", 0, 100, 40)
    disk = st.slider("Disk I/O", 0, 100, 30)
    network = st.slider("Network Throughput", 0, 200, 50)
    
    if st.button("🔮 Predict Power", type="primary"):
        if model:
            features = np.array([[cpu, memory, disk, network, temp, 0, 0, 0, 0, 0]])
            features_reshaped = features.reshape(1, -1)
            pred = model.predict(features_reshaped)
            st.session_state.prediction = pred[0]
            st.success(f"✅ Predicted Power: {pred[0]:.1f} W")
        else:
            st.error("❌ Model not found. Train first!")

# Main content
col1, col2, col3, col4 = st.columns(4)
# Add export button
if st.button("📥 Export Predictions"):
    if 'prediction' in st.session_state:
        export_data = pd.DataFrame({
            'timestamp': [pd.Timestamp.now()],
            'cpu': [cpu],
            'temperature': [temp],
            'memory': [memory],
            'predicted_power': [st.session_state.prediction]
        })
        export_data.to_csv('predictions_export.csv', index=False)
        st.success("✅ Predictions exported to predictions_export.csv")
# Load data
try:
    df = pd.read_csv('data.csv')
    
    with col1:
        st.metric("📊 Total Records", len(df))
    with col2:
        st.metric("⚡ Avg Power", f"{df['power_consumption'].mean():.1f} W")
    with col3:
        st.metric("💻 Avg CPU", f"{df['cpu_utilization'].mean():.1f} %")
    with col4:
        st.metric("🌡️ Avg Temp", f"{df['temperature'].mean():.1f} °C")
    
    
    # Charts
    st.subheader("📈 Power Consumption Trend")
    fig, ax = plt.subplots(figsize=(12, 4))
    sample = df.head(500)
    ax.plot(sample['power_consumption'].values, linewidth=1, color='blue', alpha=0.7)
    ax.set_xlabel("Time Steps")
    ax.set_ylabel("Power (W)")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    # Show prediction
    if 'prediction' in st.session_state:
        st.subheader("🎯 Current Prediction")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Predicted Power", f"{st.session_state.prediction:.1f} W")
        with col2:
            avg_power = df['power_consumption'].mean()
            delta = st.session_state.prediction - avg_power
            st.metric("vs Average", f"{delta:+.1f} W")
        with col3:
            status = "Normal" if 80 < st.session_state.prediction < 160 else "High" if st.session_state.prediction >= 160 else "Low"
            st.metric("Status", status)
            
except FileNotFoundError:
    st.info("📂 No data found. Please generate data first.")
# Add Feature Importance
if model and hasattr(model, 'feature_importances_'):
    st.subheader("📊 Feature Importance")
    feature_names = ['CPU', 'Memory', 'Disk', 'Network', 'Temp', 'Lag1', 'Lag2', 'Lag3', 'Lag4', 'Lag5']
    importances = model.feature_importances_[:10]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(feature_names[:len(importances)], importances)
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance for Power Prediction")
    st.pyplot(fig)
    
st.markdown("---")
st.caption("AIPMS - AI-Driven Power Management System | Built with Python 3.14")