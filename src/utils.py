import os
import logging
import joblib
import pickle
import json
from datetime import datetime
import pandas as pd
import config

# Set up logging
log_file = os.path.join(config.BASE_DIR, "app.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("StockPricePrediction")

def get_logger(name):
    """Returns a logger with the specified name."""
    return logging.getLogger(f"StockPricePrediction.{name}")

def save_model_joblib(obj, filename):
    """Saves a model or object using joblib."""
    path = os.path.join(config.MODELS_DIR, filename)
    try:
        joblib.dump(obj, path)
        logger.info(f"Successfully saved model to {path} using joblib")
        return path
    except Exception as e:
        logger.error(f"Error saving model to {path}: {str(e)}")
        raise e

def load_model_joblib(filename):
    """Loads a model or object using joblib."""
    path = os.path.join(config.MODELS_DIR, filename)
    if not os.path.exists(path):
        logger.warning(f"File {path} does not exist")
        return None
    try:
        obj = joblib.load(path)
        logger.info(f"Successfully loaded model from {path} using joblib")
        return obj
    except Exception as e:
        logger.error(f"Error loading model from {path}: {str(e)}")
        raise e

def save_model_pickle(obj, filename):
    """Saves an object using pickle."""
    path = os.path.join(config.MODELS_DIR, filename)
    try:
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        logger.info(f"Successfully saved model to {path} using pickle")
        return path
    except Exception as e:
        logger.error(f"Error saving model to {path}: {str(e)}")
        raise e

def load_model_pickle(filename):
    """Loads an object using pickle."""
    path = os.path.join(config.MODELS_DIR, filename)
    if not os.path.exists(path):
        logger.warning(f"File {path} does not exist")
        return None
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"Successfully loaded model from {path} using pickle")
        return obj
    except Exception as e:
        logger.error(f"Error loading model from {path}: {str(e)}")
        raise e

def save_lstm_model(model, filename):
    """Saves a Keras/TensorFlow LSTM model."""
    path = os.path.join(config.MODELS_DIR, filename)
    try:
        model.save(path)
        logger.info(f"Successfully saved LSTM model to {path}")
        return path
    except Exception as e:
        logger.error(f"Error saving LSTM model to {path}: {str(e)}")
        raise e

def load_lstm_model(filename):
    """Loads a Keras/TensorFlow LSTM model."""
    path = os.path.join(config.MODELS_DIR, filename)
    if not os.path.exists(path):
        logger.warning(f"LSTM model path {path} does not exist")
        return None
    try:
        from tensorflow.keras.models import load_model
        model = load_model(path)
        logger.info(f"Successfully loaded LSTM model from {path}")
        return model
    except Exception as e:
        logger.error(f"Error loading LSTM model from {path}: {str(e)}")
        return None

def log_prediction_history(ticker, horizon, predictions_summary):
    """Logs prediction queries to a JSON file."""
    history_file = os.path.join(config.DATA_DIR, "prediction_history.json")
    history = []
    
    if os.path.exists(history_file):
        try:
            with open(history_file, "r") as f:
                history = json.load(f)
        except Exception:
            history = []
            
    history.append({
        "timestamp": datetime.now().isoformat(),
        "ticker": ticker,
        "horizon": horizon,
        "predictions": predictions_summary
    })
    
    # Limit history to last 100 entries
    history = history[-100:]
    
    try:
        with open(history_file, "w") as f:
            json.dump(history, f, indent=4)
    except Exception as e:
        logger.error(f"Failed to save prediction history: {str(e)}")

def load_prediction_history():
    """Loads the prediction history list."""
    history_file = os.path.join(config.DATA_DIR, "prediction_history.json")
    if not os.path.exists(history_file):
        return []
    try:
        with open(history_file, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load prediction history: {str(e)}")
        return []
