"""
Data preprocessing and feature engineering
Fully compatible with pandas 3.0+
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

class DataPreprocessor:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.feature_columns = [
            'cpu_utilization', 'memory_usage', 'disk_io',
            'network_throughput', 'temperature'
        ]
        self.target_column = 'power_consumption'
        
    def load_data(self, filepath):
        """Load data from CSV file"""
        return pd.read_csv(filepath, parse_dates=['timestamp'])
    
    def handle_missing_values(self, df, method='forward_fill'):
        """Handle missing values in dataset - FIXED for pandas 3.0+"""
        if method == 'forward_fill':
            # Use ffill() instead of fillna(method='ffill')
            return df.ffill()
        elif method == 'interpolate':
            return df.interpolate(method='linear')
        else:
            return df.dropna()
    
    def create_lag_features(self, df, target_col, lags=[1, 2, 3]):
        """Create lag features for time series prediction"""
        for lag in lags:
            df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        return df
    
    def normalize_data(self, df):
        """Normalize features using Min-Max scaling"""
        # Get only existing columns
        available_cols = [col for col in self.feature_columns if col in df.columns]
        if not available_cols:
            # If none of the expected columns exist, use all numeric columns
            available_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            # Remove target column from features
            if self.target_column in available_cols:
                available_cols.remove(self.target_column)
        
        # Handle empty case
        if not available_cols:
            return df
        
        features = df[available_cols].values
        scaled_features = self.scaler.fit_transform(features)
        
        df_scaled = df.copy()
        for i, col in enumerate(available_cols):
            if i < len(scaled_features[0]):
                df_scaled[col] = scaled_features[:, i]
            
        return df_scaled
    
    def create_sequences(self, df, sequence_length=10):
        """Create sequences for training"""
        X, y = [], []
        
        # Get numeric columns only
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Make sure target column exists
        if self.target_column not in numeric_cols:
            # Try to find power_consumption in columns
            for col in df.columns:
                if 'power' in col.lower() or 'consumption' in col.lower():
                    self.target_column = col
                    break
            if self.target_column not in numeric_cols:
                raise ValueError(f"Target column not found. Available: {numeric_cols}")
        
        # Prepare data
        data = df[numeric_cols].values
        target_idx = numeric_cols.index(self.target_column)
        
        # Ensure we have enough data
        if len(data) <= sequence_length:
            print(f"⚠️ Not enough data: {len(data)} rows, need {sequence_length + 1}")
            return np.array([]), np.array([])
        
        for i in range(sequence_length, len(data)):
            X.append(data[i-sequence_length:i])
            y.append(data[i, target_idx])
            
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
    
    def prepare_data_for_lstm(self, df, sequence_length=10):
        """Complete data preparation pipeline"""
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Create lag features
        df = self.create_lag_features(df, self.target_column)
        
        # Normalize data
        df_scaled = self.normalize_data(df)
        
        # Prepare sequences
        X, y = self.create_sequences(df_scaled, sequence_length)
        
        return X, y
    
    def split_data(self, X, y, test_size=0.15, val_size=0.15):
        """Split data into train, validation, and test sets"""
        if len(X) == 0:
            return np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )
        
        # Second split: train vs val
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, shuffle=False
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test