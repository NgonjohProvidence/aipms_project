"""
Make predictions with trained model
"""
import numpy as np
import pandas as pd
import joblib

print("=" * 60)
print("🔮 AIPMS Power Prediction")
print("=" * 60)

# Load model
print("\n📂 Loading model...")
try:
    model = joblib.load('model.pkl')
    print("   ✅ Model loaded successfully")
except:
    print("   ❌ Model not found. Please run train_real.py first")
    exit()

# Get input from user
print("\n📊 Enter current system metrics:")
cpu = float(input("   CPU Utilization (%): ") or "50")
temp = float(input("   Temperature (°C): ") or "25")
memory = float(input("   Memory Usage (%): ") or "40")
disk = float(input("   Disk I/O: ") or "30")
network = float(input("   Network Throughput: ") or "50")

# Create feature vector (matching training data shape)
# Using the same features as training: cpu, memory, disk, network, temp
features = np.array([[cpu, memory, disk, network, temp, 0, 0, 0, 0, 0]])
# Reshape for model (sequence_length=10, n_features=10)
features_reshaped = features.reshape(1, 10, 10)

# Predict
print("\n🔮 Predicting power consumption...")
try:
    prediction = model.predict(features_reshaped.reshape(1, -1))
    print(f"\n   ⚡ Predicted Power: {prediction[0]:.2f} W")
    
    # Add some context
    if prediction[0] < 80:
        print("   📊 Status: Low power consumption")
    elif prediction[0] < 150:
        print("   📊 Status: Normal power consumption")
    else:
        print("   📊 Status: High power consumption")
        
except Exception as e:
    print(f"   ❌ Error: {e}")
    print("   Try running train_real.py first")

print("\n" + "=" * 60)