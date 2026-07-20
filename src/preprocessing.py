import os
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import config
from src.utils import get_logger

logger = get_logger("preprocessing")

def download_stock_data(ticker: str, period: str = "5y") -> pd.DataFrame:
    """
    Downloads historical stock data from Yahoo Finance API.
    
    Args:
        ticker (str): The stock ticker symbol (e.g., 'AAPL').
        period (str): The historical data period ('1y', '3y', '5y', '10y').
        
    Returns:
        pd.DataFrame: Stock dataframe with Open, High, Low, Close, Adj Close, Volume.
    """
    logger.info(f"Downloading historical data for {ticker} with period {period}...")
    try:
        period_map = {"1 year": "1y", "3 years": "3y", "5 years": "5y", "10 years": "10y"}
        yf_period = period_map.get(period, period)
        
        stock = yf.Ticker(ticker)
        df = stock.history(period=yf_period)
        
        if df.empty:
            raise ValueError(f"No data returned for ticker '{ticker}' from Yahoo Finance.")
            
        logger.info(f"Downloaded {len(df)} records for {ticker}")
        
        if "Adj Close" not in df.columns and "Close" in df.columns:
            df["Adj Close"] = df["Close"]
            
        required_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        for col in required_cols:
            if col not in df.columns:
                df[col] = np.nan
                
        df = df[required_cols]
        return df
    except Exception as e:
        logger.error(f"Error downloading stock data for {ticker}: {str(e)}")
        raise e

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans stock data by handling missing values, duplicates, and outliers.
    
    Args:
        df (pd.DataFrame): Stock price dataframe.
        
    Returns:
        pd.DataFrame: Cleaned dataframe.
    """
    logger.info("Cleaning stock data...")
    cleaned_df = df.copy()
    
    if cleaned_df.index.duplicated().any():
        logger.info("Removing duplicate index rows...")
        cleaned_df = cleaned_df[~cleaned_df.index.duplicated(keep="first")]
        
    for col in cleaned_df.columns:
        cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors="coerce")
        
    missing_count = cleaned_df.isnull().sum().sum()
    if missing_count > 0:
        logger.info(f"Found {missing_count} missing values. Imputing with ffill/bfill...")
        cleaned_df = cleaned_df.ffill().bfill()
        
    for col in ["Close", "Volume"]:
        rolling_mean = cleaned_df[col].rolling(window=20, min_periods=1).mean()
        rolling_std = cleaned_df[col].rolling(window=20, min_periods=1).std()
        
        threshold = 3.5
        z_scores = (cleaned_df[col] - rolling_mean) / (rolling_std + 1e-8)
        
        outliers = np.abs(z_scores) > threshold
        outlier_count = outliers.sum()
        if outlier_count > 0:
            logger.info(f"Handling {outlier_count} outliers in {col} by capping them...")
            upper_bound = rolling_mean + threshold * rolling_std
            lower_bound = rolling_mean - threshold * rolling_std
            cleaned_df[col] = np.where(z_scores > threshold, upper_bound, cleaned_df[col])
            cleaned_df[col] = np.where(z_scores < -threshold, lower_bound, cleaned_df[col])
            
    return cleaned_df

def prepare_splits(df: pd.DataFrame, test_size: float = 0.2) -> tuple:
    """
    Splits stock data into Train and Test sets chronologically.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        test_size (float): Proportion of data to include in the test split.
        
    Returns:
        tuple: (train_df, test_df)
    """
    logger.info(f"Splitting data with test_size={test_size} chronologically...")
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    logger.info(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
    return train_df, test_df

def scale_features(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list, target_col: str = "Close") -> tuple:
    """
    Scales the input features and target using MinMaxScaler.
    
    Args:
        train_df (pd.DataFrame): Training dataframe.
        test_df (pd.DataFrame): Testing dataframe.
        feature_cols (list): List of columns to scale.
        target_col (str): Target column to scale.
        
    Returns:
        tuple: (train_scaled_X, test_scaled_X, train_scaled_y, test_scaled_y, scaler_X, scaler_y)
    """
    logger.info("Scaling features and target using MinMaxScaler...")
    
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    
    # Scale X features
    train_X = train_df[feature_cols].copy()
    test_X = test_df[feature_cols].copy()
    
    train_scaled_X = pd.DataFrame(scaler_X.fit_transform(train_X), columns=feature_cols, index=train_df.index)
    test_scaled_X = pd.DataFrame(scaler_X.transform(test_X), columns=feature_cols, index=test_df.index)
    
    # Scale y target
    # MinMaxScaler needs 2D inputs
    train_y = train_df[[target_col]].copy()
    test_y = test_df[[target_col]].copy()
    
    train_scaled_y = pd.Series(scaler_y.fit_transform(train_y).flatten(), index=train_df.index, name=target_col)
    test_scaled_y = pd.Series(scaler_y.transform(test_y).flatten(), index=test_df.index, name=target_col)
    
    return train_scaled_X, test_scaled_X, train_scaled_y, test_scaled_y, scaler_X, scaler_y
