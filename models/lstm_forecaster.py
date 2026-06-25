"""
Simplified forecaster using scikit-learn (No TensorFlow needed)
Works with Python 3.14+
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
import joblib
import os

class LSTMForecaster:
    def __init__(self, sequence_length=20, n_features=10):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        
    def build_model(self):
        """Use Random Forest instead of LSTM"""
        self.model = RandomForestRegressor(
            n_estimators=50,  # Reduced for faster training
            max_depth=10,
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        )
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """Train the model"""
        if self.model is None:
            self.build_model()
        
        # Check if data is empty
        if len(X_train) == 0:
            print("⚠️ No training data available!")
            return self.model
        
        # Reshape for sklearn
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        self.model.fit(X_train_flat, y_train)
        
        # Evaluate on validation if available
        if len(X_val) > 0:
            X_val_flat = X_val.reshape(X_val.shape[0], -1)
            val_pred = self.model.predict(X_val_flat)
            mape = mean_absolute_percentage_error(y_val, val_pred) * 100
            print(f"✅ Validation MAPE: {mape:.2f}%")
        else:
            print("✅ Model trained (no validation data)")
        
        return self.model
    
    def predict(self, X):
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() or load_model() first.")
        
        if len(X) == 0:
            return np.array([])
        
        # Handle different input shapes
        if len(X.shape) == 3:
            X_flat = X.reshape(X.shape[0], -1)
        else:
            X_flat = X
        return self.model.predict(X_flat)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        if len(X_test) == 0:
            return {'rmse': 0, 'mape': 0, 'predictions': np.array([])}
        
        predictions = self.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mape = mean_absolute_percentage_error(y_test, predictions) * 100
        r2 = r2_score(y_test, predictions)
        
        return {
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
            'predictions': predictions
        }
    
def save_model(self, path):
    """Save model to disk"""
    # Create directory if it doesn't exist
    dir_name = os.path.dirname(path)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)
    joblib.dump(self.model, path)
    print(f"✅ Model saved to {path}")
    
    def load_model(self, path):
        """Load model from disk"""
        if not os.path.exists(path):
            print(f"⚠️ Model not found at {path}, creating new model")
            self.build_model()
            return
        
        self.model = joblib.load(path)
        print(f"✅ Model loaded from {path}")
    
    def summary(self):
        """Print model summary"""
        if self.model is None:
            print("⚠️ Model not built yet")
        else:
            print("Model: RandomForestRegressor")
            print(f"n_estimators: {self.model.n_estimators}")
            print(f"max_depth: {self.model.max_depth}")
            print(f"Features: {self.model.n_features_in_}")