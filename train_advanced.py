"""
Train Advanced Model with Hyperparameter Tuning
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from data.preprocessor import DataPreprocessor

print("=" * 60)
print("🚀 Advanced Model Training with Hyperparameter Tuning")
print("=" * 60)

# Load data
print("\n📊 Loading data...")
df = pd.read_csv('data.csv')
prep = DataPreprocessor()
X, y = prep.prepare_data_for_lstm(df, sequence_length=10)

# Flatten X for sklearn
X_flat = X.reshape(X.shape[0], -1)

# Split
split_idx = int(0.8 * len(X_flat))
X_train, X_test = X_flat[:split_idx], X_flat[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# Hyperparameter tuning
print("\n🔍 Tuning hyperparameters...")
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf = RandomForestRegressor(random_state=42, n_jobs=-1)
grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
grid_search.fit(X_train, y_train)

print(f"✅ Best parameters: {grid_search.best_params_}")

# Train best model
print("\n🧠 Training best model...")
best_model = grid_search.best_estimator_
best_model.fit(X_train, y_train)

# Evaluate
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score

predictions = best_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
mape = mean_absolute_percentage_error(y_test, predictions) * 100
r2 = r2_score(y_test, predictions)

print(f"\n📈 Results:")
print(f"   RMSE: {rmse:.2f} W")
print(f"   MAPE: {mape:.2f}%")
print(f"   R²: {r2:.3f}")

# Save
joblib.dump(best_model, 'model_advanced.pkl')
print("✅ Model saved to model_advanced.pkl")