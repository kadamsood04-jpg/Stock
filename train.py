import os
import sys
import argparse
import time
import json
import pandas as pd
import numpy as np

# Add the project root directory to the python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from src.preprocessing import download_stock_data, clean_data, prepare_splits, scale_features
from src.feature_engineering import create_features_pipeline
from src.model_training import prepare_ml_data, prepare_lstm_data, train_linear_regression, train_random_forest, train_lstm, has_tensorflow
from src.evaluation import evaluate_predictions, compare_models
from src.utils import get_logger, save_model_joblib, save_model_pickle, save_lstm_model

logger = get_logger("train_cli")

def main():
    parser = argparse.ArgumentParser(description="Train Stock Price Prediction Models.")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Stock ticker symbol (default: AAPL)")
    parser.add_argument("--period", type=str, default="5y", choices=["1y", "3y", "5y", "10y", "1 year", "3 years", "5 years", "10 years"], help="Data period (default: 5y)")
    parser.add_argument("--horizon", type=int, default=30, choices=[7, 15, 30, 60, 90], help="Prediction horizon in days (default: 30)")
    parser.add_argument("--lookback", type=int, default=60, help="LSTM lookback window (default: 60)")
    parser.add_argument("--epochs", type=int, default=15, help="LSTM training epochs (default: 15)")
    parser.add_argument("--no-tune", action="store_true", help="Disable RF hyperparameter tuning (saves time)")
    
    args = parser.parse_args()
    
    ticker = args.ticker.upper()
    period = args.period
    horizon = args.horizon
    lookback = args.lookback
    epochs = args.epochs
    tune_rf = not args.no_tune
    
    logger.info(f"=== Starting Training Pipeline for {ticker} (Horizon: {horizon} Days) ===")
    
    # 1. Download data
    try:
        df_raw = download_stock_data(ticker, period)
    except Exception as e:
        logger.error(f"Failed to download data: {str(e)}")
        sys.exit(1)
        
    # 2. Clean data
    df_cleaned = clean_data(df_raw)
    
    # 3. Feature engineering
    df_features = create_features_pipeline(df_cleaned)
    
    # Save the columns used as features
    features_list = config.FEATURE_COLS
    save_model_joblib(features_list, f"{ticker}_{horizon}_{config.FEATURE_LIST_FILE}")
    
    # 4. Train/Test Split (needed to fit the scalers on training partition only to avoid leakage)
    train_df, test_df = prepare_splits(df_features, test_size=config.TEST_SIZE)
    
    # 5. Scale features using the training statistics
    train_scaled_X, test_scaled_X, train_scaled_y, test_scaled_y, scaler_X, scaler_y = scale_features(train_df, test_df, features_list)
    save_model_joblib(scaler_X, f"{ticker}_{horizon}_scaler_X.joblib")
    save_model_joblib(scaler_y, f"{ticker}_{horizon}_scaler_y.joblib")
    
    # Concatenate train and test to get the full chronological scaled dataset
    full_scaled_X = pd.concat([train_scaled_X, test_scaled_X])
    full_scaled_y = pd.concat([train_scaled_y, test_scaled_y])
    
    # Prepare full data for classical ML
    X_full_ml, y_full_ml, X_forecast_ml = prepare_ml_data(full_scaled_X, full_scaled_y, horizon)
    
    # Prepare full data for LSTM
    X_full_lstm, y_full_lstm, X_forecast_lstm = prepare_lstm_data(full_scaled_X, full_scaled_y, horizon, lookback)
    
    # Ensure full datasets are not empty
    if len(X_full_ml) == 0 or len(X_full_lstm) == 0:
        logger.error("Dataset size is too small for the selected horizon and lookback window.")
        sys.exit(1)
        
    # Split the prepared sequences chronologically (80/20)
    split_idx_ml = int(len(X_full_ml) * (1 - config.TEST_SIZE))
    X_train_ml, X_test_ml = X_full_ml[:split_idx_ml], X_full_ml[split_idx_ml:]
    y_train_ml, y_test_ml = y_full_ml[:split_idx_ml], y_full_ml[split_idx_ml:]
    
    split_idx_lstm = int(len(X_full_lstm) * (1 - config.TEST_SIZE))
    X_train_lstm, X_test_lstm = X_full_lstm[:split_idx_lstm], X_full_lstm[split_idx_lstm:]
    y_train_lstm, y_test_lstm = y_full_lstm[:split_idx_lstm], y_full_lstm[split_idx_lstm:]
    
    # Ensure test partitions have data
    if len(X_test_ml) == 0 or len(X_test_lstm) == 0:
        logger.error("Test partition size is too small. Please select a larger historical data range.")
        sys.exit(1)
        
    results = {}
    
    # ---------------------------------------------
    # Model 1: Linear Regression
    # ---------------------------------------------
    logger.info("--- Training Linear Regression ---")
    start_time = time.time()
    lr_model = train_linear_regression(X_train_ml, y_train_ml)
    train_time = time.time() - start_time
    
    start_time = time.time()
    y_pred_lr = lr_model.predict(X_test_ml)
    predict_time = time.time() - start_time
    
    # Inverse scale predictions and targets for real-world metrics evaluation
    # scaler_y needs a 2D shape (N, H), we can scale it directly
    y_test_ml_inv = scaler_y.inverse_transform(y_test_ml)
    y_pred_lr_inv = scaler_y.inverse_transform(y_pred_lr)
    
    lr_metrics = evaluate_predictions(y_test_ml_inv, y_pred_lr_inv)
    results["Linear Regression"] = {
        "metrics": lr_metrics,
        "train_time": train_time,
        "predict_time": predict_time
    }
    # Save Model
    save_model_joblib(lr_model, f"{ticker}_{horizon}_linear_regression.joblib")
    
    # ---------------------------------------------
    # Model 2: Random Forest Regressor
    # ---------------------------------------------
    logger.info("--- Training Random Forest ---")
    start_time = time.time()
    rf_model = train_random_forest(X_train_ml, y_train_ml, tune=tune_rf)
    train_time = time.time() - start_time
    
    start_time = time.time()
    y_pred_rf = rf_model.predict(X_test_ml)
    predict_time = time.time() - start_time
    
    y_pred_rf_inv = scaler_y.inverse_transform(y_pred_rf)
    
    rf_metrics = evaluate_predictions(y_test_ml_inv, y_pred_rf_inv)
    results["Random Forest"] = {
        "metrics": rf_metrics,
        "train_time": train_time,
        "predict_time": predict_time
    }
    # Save Model
    save_model_joblib(rf_model, f"{ticker}_{horizon}_random_forest.joblib")
    save_model_pickle(rf_model, f"{ticker}_{horizon}_random_forest.pkl")
    
    # ---------------------------------------------
    # Model 3: LSTM Neural Network
    # ---------------------------------------------
    if has_tensorflow:
        logger.info("--- Training LSTM Network ---")
        start_time = time.time()
        lstm_model, lstm_history = train_lstm(
            X_train_lstm, y_train_lstm, 
            lookback=lookback, 
            num_features=len(features_list), 
            horizon=horizon, 
            epochs=epochs
        )
        train_time = time.time() - start_time
        
        start_time = time.time()
        y_pred_lstm = lstm_model.predict(X_test_lstm)
        predict_time = time.time() - start_time
        
        y_test_lstm_inv = scaler_y.inverse_transform(y_test_lstm)
        y_pred_lstm_inv = scaler_y.inverse_transform(y_pred_lstm)
        
        lstm_metrics = evaluate_predictions(y_test_lstm_inv, y_pred_lstm_inv)
        results["LSTM"] = {
            "metrics": lstm_metrics,
            "train_time": train_time,
            "predict_time": predict_time
        }
        # Save LSTM model
        save_lstm_model(lstm_model, f"{ticker}_{horizon}_lstm.h5")
        
        # Save loss history to json
        history_dict = lstm_history.history
        history_file = os.path.join(config.MODELS_DIR, f"{ticker}_{horizon}_lstm_history.json")
        with open(history_file, "w") as f:
            json.dump(history_dict, f)
    else:
        logger.warning("TensorFlow/Keras is not installed. Skipping LSTM Neural Network training.")
        
    # ---------------------------------------------
    # Model Comparison & Best Model Selection
    # ---------------------------------------------
    logger.info("--- Generating Model Comparison ---")
    df_compare = compare_models(results)
    print("\nModel Comparison Table:")
    print(df_compare.to_string(index=False))
    
    # Identify the best model (using RMSE)
    best_model_name = df_compare.loc[df_compare["RMSE"].idxmin()]["Model"]
    logger.info(f"Best model based on RMSE: {best_model_name}")
    
    # Save comparison metrics
    comparison_file = os.path.join(config.MODELS_DIR, f"{ticker}_{horizon}_{config.METRICS_FILE}")
    df_compare.to_json(comparison_file, orient="records", indent=4)
    
    logger.info(f"=== Training completed successfully for {ticker}! Saved models in {config.MODELS_DIR} ===")

if __name__ == "__main__":
    main()
