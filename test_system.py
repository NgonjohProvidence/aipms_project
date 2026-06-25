"""
Quick test - verifies pandas fillna fix
"""
import pandas as pd
import numpy as np

print("Testing pandas 3.0+ compatibility...")

# Create sample data with missing values
df = pd.DataFrame({
    'A': [1, 2, np.nan, 4, 5],
    'B': [10, np.nan, 30, 40, 50]
})

print("Original:")
print(df)

# Test ffill() (new way)
df_filled = df.ffill()
print("\nAfter ffill():")
print(df_filled)

print("\n✅ pandas ffill() works!")

# Test full preprocessor
print("\nTesting full preprocessor...")
from data.preprocessor import DataPreprocessor
from data.data_generator import DataGenerator

# Generate data
gen = DataGenerator(num_servers=2, days=1)
df = gen.generate_dataset()
print(f"Generated {len(df)} rows")

# Preprocess
prep = DataPreprocessor()
X, y = prep.prepare_data_for_lstm(df, sequence_length=5)
print(f"X shape: {X.shape}, y shape: {y.shape}")

print("\n✅ All tests passed!")