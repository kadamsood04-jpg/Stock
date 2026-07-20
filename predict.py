import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add the project root directory to the python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from src.preprocessing import download_stock_data, clean_data
from src.feature_engineering import create_features_pipeline
from src.utils import (
    get_logger, 
    load_model_joblib, 
    load_lstm_model, 
    log_prediction_history
)

logger = get_logger("predict_cli")

def get_forecast_dates(start_date, days):
    """Generates next N business days starting from start_date."""
    dates = []
    current_date = start_date
    while len(dates) < days:
        current_date += timedelta(days=1)
        # Check if weekday (0-4 are Monday-Friday)
        if current_date.weekday() < 5:
            dates.append(current_date.strftime("%Y-%m-%d"))
    return dates

def main():
    parser = argparse.ArgumentParser(description="Forecast Future Stock Prices.")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Stock ticker symbol (default: AAPL)")
    parser.add_argument("--horizon", type=int, default=30, choices=[7, 15, 30, 60, 90], help="Forecast horizon in days (default: 30)")
    parser.add_argument("--model", type=str, default="all", choices=["lr", "rf", "lstm", "all"], help="Model to use (default: all)")
    parser.add_argument("--output", type=str, default=None, help="Path to save forecast CSV (default: saved to data/)")
    
    args = parser.parse_args()
    
    ticker = args.ticker.upper()
    horizon = args.horizon
    model_choice = args.model
    
    logger.info(f"=== Running Future Forecast Pipeline for {ticker} (Horizon: {horizon} Days) ===")
    
    # 1. Load configuration and scalers
    scaler_X_file = f"{ticker}_{horizon}_scaler_X.joblib"
    scaler_y_file = f"{ticker}_{horizon}_scaler_y.joblib"
    feature_list_file = f"{ticker}_{horizon}_{config.FEATURE_LIST_FILE}"
    
    scaler_X = load_model_joblib(scaler_X_file)
    scaler_y = load_model_joblib(scaler_y_file)
    features_list = load_model_joblib(feature_list_file)
    
    if scaler_X is None or scaler_y is None or features_list is None:
        logger.error(f"Saved scalers/feature lists not found for {ticker} and horizon {horizon}. Please train models first using: python train.py --ticker {ticker} --horizon {horizon}")
        sys.exit(1)
        
    # 2. Download the latest data
    # We download 1 year of data to calculate rolling technical indicators safely
    try:
        df_raw = download_stock_data(ticker, period="1y")
    except Exception as e:
        logger.error(f"Failed to download recent market data: {str(e)}")
        sys.exit(1)
        
    # 3. Clean and feature engineer
    df_cleaned = clean_data(df_raw)
    df_features = create_features_pipeline(df_cleaned)
    
    last_historical_date = df_features.index[-1]
    last_historical_price = df_features["Close"].iloc[-1]
    
    # 4. Scale features
    # Transform last values using the pre-fit X scaler
    scaled_features_df = pd.DataFrame(
        scaler_X.transform(df_features[features_list]), 
        columns=features_list, 
        index=df_features.index
    )
    
    forecasts = {}
    forecast_dates = get_forecast_dates(last_historical_date, horizon)
    
    # Generate predictions
    # A. Linear Regression
    if model_choice in ["lr", "all"]:
        lr_file = f"{ticker}_{horizon}_linear_regression.joblib"
        lr_model = load_model_joblib(lr_file)
        if lr_model is not None:
            # Reshape last row of features for ML
            X_forecast = scaled_features_df.iloc[-1].values.reshape(1, -1)
            y_pred_scaled = lr_model.predict(X_forecast)
            y_pred_inv = scaler_y.inverse_transform(y_pred_scaled).flatten()
            forecasts["Linear Regression"] = y_pred_inv
        else:
            logger.warning(f"Linear Regression model file {lr_file} not found.")
            
    # B. Random Forest
    if model_choice in ["rf", "all"]:
        rf_file = f"{ticker}_{horizon}_random_forest.joblib"
        rf_model = load_model_joblib(rf_file)
        if rf_model is not None:
            X_forecast = scaled_features_df.iloc[-1].values.reshape(1, -1)
            y_pred_scaled = rf_model.predict(X_forecast)
            y_pred_inv = scaler_y.inverse_transform(y_pred_scaled).flatten()
            forecasts["Random Forest"] = y_pred_inv
        else:
            logger.warning(f"Random Forest model file {rf_file} not found.")
            
    # C. LSTM
    if model_choice in ["lstm", "all"]:
        lstm_file = f"{ticker}_{horizon}_lstm.h5"
        lstm_model = load_lstm_model(lstm_file)
        if lstm_model is not None:
            # LSTM needs sequence of shape (1, lookback, num_features)
            # Find sequence length from model input shape
            lookback = lstm_model.input_shape[1]
            if len(scaled_features_df) >= lookback:
                X_forecast_seq = scaled_features_df.iloc[-lookback:].values.reshape(1, lookback, -1)
                y_pred_scaled = lstm_model.predict(X_forecast_seq)
                y_pred_inv = scaler_y.inverse_transform(y_pred_scaled).flatten()
                forecasts["LSTM"] = y_pred_inv
            else:
                logger.error(f"Not enough recent historical data to formulate LSTM lookback sequence of size {lookback}.")
        else:
            logger.warning(f"LSTM model file {lstm_file} not found.")
            
    if not forecasts:
        logger.error("No models were loaded successfully. Cannot generate forecasts.")
        sys.exit(1)
        
    # Compile forecast results dataframe
    forecast_df = pd.DataFrame({"Date": forecast_dates})
    for model_name, preds in forecasts.items():
        forecast_df[model_name] = preds
        
    print("\nForecast Results:")
    print(forecast_df.to_string(index=False))
    
    # Save output
    output_path = args.output
    if output_path is None:
        output_path = os.path.join(config.DATA_DIR, f"{ticker}_{horizon}_predictions.csv")
        
    forecast_df.to_csv(output_path, index=False)
    logger.info(f"Forecast saved to {output_path}")
    
    # Log history
    summary_history = {}
    for model_name, preds in forecasts.items():
        summary_history[model_name] = {
            "first_day": float(preds[0]),
            "last_day": float(preds[-1]),
            "min_forecast": float(preds.min()),
            "max_forecast": float(preds.max())
        }
    log_prediction_history(ticker, horizon, summary_history)
    
if __name__ == "__main__":
    main()
