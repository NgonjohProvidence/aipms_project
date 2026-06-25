"""
Configuration settings for AIPMS
"""
import os

class Config:
    # Data settings
    SEQUENCE_LENGTH = 20
    BATCH_SIZE = 32
    EPOCHS = 50
    TEST_SIZE = 0.15
    VALIDATION_SIZE = 0.15
    
    # LSTM Model settings
    LSTM_UNITS_1 = 64
    LSTM_UNITS_2 = 32
    DROPOUT_RATE = 0.2
    LEARNING_RATE = 0.001
    
    # DQN settings
    DISCOUNT_FACTOR = 0.95
    INITIAL_EPSILON = 1.0
    FINAL_EPSILON = 0.05
    EPSILON_DECAY = 0.995
    REPLAY_BUFFER_SIZE = 50000
    BATCH_SIZE_RL = 64
    
    # Monitoring settings
    SCRAPE_INTERVAL = 10  # seconds
    FORECAST_HORIZON = 15  # minutes
    
    # Reward function
    SLA_PENALTY = 10.0
    ENERGY_WEIGHT = 1.0
    
    # System limits
    MAX_TEMPERATURE = 35  # Celsius
    MIN_POWER = 50  # Watts
    MAX_POWER = 300  # Watts
    
    # Paths
    DATA_PATH = "./data/"
    MODEL_PATH = "./models/saved/"
    LOG_PATH = "./logs/"
    
    # Create directories
    os.makedirs(DATA_PATH, exist_ok=True)
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(LOG_PATH, exist_ok=True)