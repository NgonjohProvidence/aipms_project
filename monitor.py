"""
Real-time monitoring simulation
"""
import time
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

print("=" * 60)
print("📊 Real-time Power Monitoring")
print("=" * 60)

# Load model
model = joblib.load('model.pkl')
print("✅ Model loaded")

print("\n🔄 Monitoring started (Ctrl+C to stop)")
print("-" * 60)

try:
    while True:
        # Simulate real-time data
        cpu = 30 + 60 * np.random.random()
        temp = 22 + cpu * 0.05 + np.random.random()
        memory = 30 + 50 * np.random.random()
        disk = 10 + 40 * np.random.random()
        network = 50 + 150 * np.random.random()
        
        # Create feature vector
        features = np.array([[cpu, memory, disk, network, temp, 0, 0, 0, 0, 0]])
        features_reshaped = features.reshape(1, -1)
        
        # Predict
        pred = model.predict(features_reshaped)[0]
        
        # Display
        timestamp = datetime.now().strftime("%H:%M:%S")
        status = "⚡" if pred > 150 else "✅" if pred < 100 else "🔵"
        print(f"{timestamp} | CPU: {cpu:5.1f}% | Temp: {temp:5.1f}°C | Power: {pred:6.1f}W {status}")
        
        time.sleep(2)
        
except KeyboardInterrupt:
    print("\n👋 Monitoring stopped")