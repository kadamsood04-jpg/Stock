import os

# Base Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
IMAGES_DIR = os.path.join(BASE_DIR, "images")

# Ensure directories exist
for directory in [DATA_DIR, MODELS_DIR, REPORTS_DIR, IMAGES_DIR]:
    os.makedirs(directory, exist_ok=True)

# Default Stock Tickers
DEFAULT_TICKERS = ["AAPL", "TSLA", "MSFT", "GOOG", "META", "NVDA", "AMZN"]

# Model Hyperparameters
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Random Forest Grid Search Space
RF_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5, 10]
}

# LSTM Training Configurations
LSTM_LOOKBACK = 60
LSTM_EPOCHS = 20  # Keep reasonable for UI training, can be configured
LSTM_BATCH_SIZE = 32
LSTM_LEARNING_RATE = 0.001
LSTM_PATIENCE = 5

# Prediction Horizons (in days)
PREDICTION_HORIZONS = [7, 15, 30, 60, 90]

# Feature names
FEATURE_COLS = [
    "SMA_10", "SMA_20", "SMA_50", "EMA_20", 
    "RSI", "MACD", "MACD_signal", 
    "BB_high", "BB_low", 
    "Daily_Return", "Volatility",
    "Lag_1", "Lag_2", "Lag_3", 
    "Rolling_Mean_7", "Rolling_Std_7"
]

# Scale configurations
SCALER_FILE = "scaler.joblib"
FEATURE_LIST_FILE = "features.joblib"
METRICS_FILE = "metrics_comparison.json"
