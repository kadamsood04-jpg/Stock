import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    has_tensorflow = True
except ImportError:
    has_tensorflow = False
import config
from src.utils import get_logger

logger = get_logger("model_training")

def prepare_ml_data(df_features: pd.DataFrame, y_series: pd.Series, horizon: int = 7) -> tuple:
    """
    Prepares features (X) and multi-step targets (Y) for classical ML models.
    
    Y will be a matrix where each row i represents the future prices: [Close_i+1, Close_i+2, ..., Close_i+horizon]
    
    Args:
        df_features (pd.DataFrame): Scaled feature dataframe.
        y_series (pd.Series): Scaled target Series.
        horizon (int): Number of future days to predict.
        
    Returns:
        tuple: (X, Y, X_forecast)
               X: features for training (shape: (N - horizon, num_features))
               Y: target matrix for training (shape: (N - horizon, horizon))
               X_forecast: feature vector from the very last row for forecasting (shape: (1, num_features))
    """
    logger.info(f"Preparing ML data for horizon={horizon}...")
    X = df_features.values
    y_raw = y_series.values
    
    N = len(df_features)
    Y_list = []
    
    for i in range(N - horizon):
        Y_list.append(y_raw[i + 1 : i + 1 + horizon])
        
    Y = np.array(Y_list)
    
    # X used for training must exclude the last 'horizon' rows because they don't have complete targets
    X_train = X[:-horizon]
    
    # X_forecast is the last row of features, used to forecast the next 'horizon' days
    X_forecast = X[-1].reshape(1, -1)
    
    return X_train, Y, X_forecast

def prepare_lstm_data(df_features: pd.DataFrame, y_series: pd.Series, horizon: int = 7, lookback: int = 60) -> tuple:
    """
    Prepares 3D sequence inputs (X) and multi-step targets (Y) for LSTM.
    
    X shape: (samples, lookback, num_features)
    Y shape: (samples, horizon)
    
    Args:
        df_features (pd.DataFrame): Scaled feature dataframe.
        y_series (pd.Series): Scaled target Series.
        horizon (int): Future prediction horizon.
        lookback (int): LSTM sequence length.
        
    Returns:
        tuple: (X_seq, Y, X_forecast_seq)
    """
    logger.info(f"Preparing LSTM data with lookback={lookback}, horizon={horizon}...")
    X = df_features.values
    y_raw = y_series.values
    
    N = len(df_features)
    X_seq_list = []
    Y_list = []
    
    for i in range(N - lookback - horizon + 1):
        X_seq_list.append(X[i : i + lookback])
        Y_list.append(y_raw[i + lookback : i + lookback + horizon])
        
    X_seq = np.array(X_seq_list)
    Y = np.array(Y_list)
    
    if len(X) >= lookback:
        X_forecast_seq = X[-lookback:].reshape(1, lookback, -1)
    else:
        X_forecast_seq = None
    
    return X_seq, Y, X_forecast_seq

def train_linear_regression(X_train: np.ndarray, y_train: np.ndarray) -> LinearRegression:
    """Trains a Linear Regression model."""
    logger.info("Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    logger.info("Linear Regression model training completed.")
    return model

def train_random_forest(X_train: np.ndarray, y_train: np.ndarray, tune: bool = True) -> RandomForestRegressor:
    """Trains a Random Forest Regressor, with optional hyperparameter tuning."""
    logger.info("Training Random Forest Regressor model...")
    base_rf = RandomForestRegressor(random_state=config.RANDOM_STATE)
    
    if tune:
        logger.info("Running RandomizedSearchCV for Random Forest hyperparameter tuning...")
        search = RandomizedSearchCV(
            estimator=base_rf,
            param_distributions=config.RF_PARAM_GRID,
            n_iter=5,
            cv=3,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
            scoring="neg_mean_squared_error"
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        logger.info(f"Random Forest tuning completed. Best Params: {search.best_params_}")
        return best_model
    else:
        base_rf.fit(X_train, y_train)
        logger.info("Random Forest baseline model training completed.")
        return base_rf

def build_lstm_architecture(lookback: int, num_features: int, horizon: int):
    """Builds the LSTM model architecture."""
    if not has_tensorflow:
        raise ImportError("TensorFlow/Keras is not installed. LSTM models cannot be built.")
    logger.info("Building LSTM Neural Network architecture...")
    model = Sequential([
        LSTM(units=64, return_sequences=True, input_shape=(lookback, num_features)),
        Dropout(0.2),
        LSTM(units=32, return_sequences=False),
        Dropout(0.2),
        Dense(units=horizon)
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=config.LSTM_LEARNING_RATE),
        loss="mean_squared_error"
    )
    return model

def train_lstm(X_train: np.ndarray, y_train: np.ndarray, lookback: int, num_features: int, horizon: int, epochs: int = None, batch_size: int = None) -> tuple:
    """Trains the LSTM Neural Network with Early Stopping."""
    if not has_tensorflow:
        raise ImportError("TensorFlow/Keras is not installed. LSTM models cannot be trained.")
    logger.info("Training LSTM Neural Network...")
    
    epochs = epochs or config.LSTM_EPOCHS
    batch_size = batch_size or config.LSTM_BATCH_SIZE
    
    model = build_lstm_architecture(lookback, num_features, horizon)
    
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=config.LSTM_PATIENCE,
        restore_best_weights=True
    )
    
    val_split = 0.1
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=val_split,
        callbacks=[early_stop],
        verbose=1,
        shuffle=False
    )
    
    logger.info("LSTM Neural Network training completed.")
    return model, history
