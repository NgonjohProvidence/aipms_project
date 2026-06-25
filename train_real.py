"""
Train AIPMS with real data
"""
import numpy as np
import pandas as pd
import joblib
from data.preprocessor import DataPreprocessor
from models.lstm_forecaster import LSTMForecaster

print("=" * 60)
print("🧠 Training AIPMS with Real Data")
print("=" * 60)

# Step 1: Generate or load data
print("\n📊 Step 1: Loading data...")
try:
    df = pd.read_csv('data.csv')
    print(f"   Loaded {len(df)} records from data.csv")
except:
    print("   No data found. Generating new data...")
    from data.data_generator import DataGenerator
    gen = DataGenerator(num_servers=10, days=7)
    df = gen.generate_dataset()
    df.to_csv('data.csv', index=False)
    print(f"   Generated {len(df)} records")

print(f"   Columns: {list(df.columns)}")

# Step 2: Preprocess
print("\n🔄 Step 2: Preprocessing...")
prep = DataPreprocessor()
X, y = prep.prepare_data_for_lstm(df, sequence_length=10)
print(f"   X shape: {X.shape}, y shape: {y.shape}")

# Step 3: Split data
print("\n📊 Step 3: Splitting data...")
X_train, X_val, X_test, y_train, y_val, y_test = prep.split_data(X, y)
print(f"   Training: {len(X_train)} samples")
print(f"   Validation: {len(X_val)} samples")
print(f"   Test: {len(X_test)} samples")

# Step 4: Train model
print("\n🧠 Step 4: Training model...")
model = LSTMForecaster(sequence_length=10, n_features=X.shape[2])
model.build_model()
model.train(X_train, y_train, X_val, y_val)

# Step 5: Evaluate
print("\n📈 Step 5: Evaluating model...")
results = model.evaluate(X_test, y_test)
print(f"   RMSE: {results['rmse']:.2f} W")
print(f"   MAPE: {results['mape']:.2f}%")
print(f"   R²: {results['r2']:.3f}")

# Step 6: Save model
print("\n💾 Step 6: Saving model...")
joblib.dump(model.model, 'model.pkl')
print("   ✅ Model saved to model.pkl")

# Step 7: Test prediction
print("\n🔮 Step 7: Testing prediction...")
test_sample = X_test[0:1]
prediction = model.predict(test_sample)
actual = y_test[0]
print(f"   Actual: {actual:.2f} W")
print(f"   Predicted: {prediction[0]:.2f} W")
print(f"   Error: {abs(actual - prediction[0]):.2f} W")

print("\n" + "=" * 60)
print("✅ Training Complete!")
print("=" * 60)