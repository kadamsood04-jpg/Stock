import pandas as pd
import numpy as np
import ta
from src.utils import get_logger

logger = get_logger("feature_engineering")

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes and adds technical analysis indicators to the stock dataframe.
    
    Indicators added:
    - SMA 10, SMA 20, SMA 50
    - EMA 20
    - RSI (14)
    - MACD & MACD Signal
    - Bollinger Bands (20 periods, 2 std dev)
    - Daily Return
    - Volatility (rolling std dev of returns)
    
    Args:
        df (pd.DataFrame): Stock dataframe with Open, High, Low, Close, Volume.
        
    Returns:
        pd.DataFrame: Stock dataframe with technical indicators.
    """
    logger.info("Calculating technical indicators...")
    feat_df = df.copy()
    
    # Close price is used for most indicators
    close_series = feat_df["Close"]
    high_series = feat_df["High"]
    low_series = feat_df["Low"]
    
    # 1. Simple Moving Averages (SMA)
    feat_df["SMA_10"] = ta.trend.sma_indicator(close_series, window=10)
    feat_df["SMA_20"] = ta.trend.sma_indicator(close_series, window=20)
    feat_df["SMA_50"] = ta.trend.sma_indicator(close_series, window=50)
    
    # 2. Exponential Moving Average (EMA)
    feat_df["EMA_20"] = ta.trend.ema_indicator(close_series, window=20)
    
    # 3. Relative Strength Index (RSI)
    feat_df["RSI"] = ta.momentum.rsi(close_series, window=14)
    
    # 4. Moving Average Convergence Divergence (MACD)
    macd_indicator = ta.trend.MACD(close_series, window_slow=26, window_fast=12, window_sign=9)
    feat_df["MACD"] = macd_indicator.macd()
    feat_df["MACD_signal"] = macd_indicator.macd_signal()
    
    # 5. Bollinger Bands
    bb_indicator = ta.volatility.BollingerBands(close_series, window=20, window_dev=2)
    feat_df["BB_high"] = bb_indicator.bollinger_hband()
    feat_df["BB_low"] = bb_indicator.bollinger_lband()
    
    # 6. Daily Return
    feat_df["Daily_Return"] = close_series.pct_change()
    
    # 7. Volatility (rolling 10-day standard deviation of daily return)
    feat_df["Volatility"] = feat_df["Daily_Return"].rolling(window=10).std()
    
    return feat_df

def add_lag_features(df: pd.DataFrame, col: str = "Close", lags: list = [1, 2, 3]) -> pd.DataFrame:
    """
    Creates lag features for a specific column.
    
    Args:
        df (pd.DataFrame): Stock dataframe.
        col (str): Column to create lags for.
        lags (list): List of lag offsets.
        
    Returns:
        pd.DataFrame: Stock dataframe with lag features.
    """
    logger.info(f"Adding lag features for {col} with offsets {lags}...")
    feat_df = df.copy()
    for lag in lags:
        feat_df[f"Lag_{lag}"] = feat_df[col].shift(lag)
    return feat_df

def add_rolling_features(df: pd.DataFrame, col: str = "Close", windows: list = [7]) -> pd.DataFrame:
    """
    Adds rolling mean and standard deviation features.
    
    Args:
        df (pd.DataFrame): Stock dataframe.
        col (str): Target column for rolling operations.
        windows (list): Windows sizes.
        
    Returns:
        pd.DataFrame: Stock dataframe with rolling features.
    """
    logger.info(f"Adding rolling features for {col} with windows {windows}...")
    feat_df = df.copy()
    for w in windows:
        feat_df[f"Rolling_Mean_{w}"] = feat_df[col].rolling(window=w).mean()
        feat_df[f"Rolling_Std_{w}"] = feat_df[col].rolling(window=w).std()
    return feat_df

def create_features_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Executes the full feature engineering pipeline.
    
    Args:
        df (pd.DataFrame): Raw clean stock price dataframe.
        
    Returns:
        pd.DataFrame: Features dataframe with no missing values.
    """
    logger.info("Executing full feature engineering pipeline...")
    
    # Run features
    df_feat = add_technical_indicators(df)
    df_feat = add_lag_features(df_feat)
    df_feat = add_rolling_features(df_feat)
    
    # Dropping the first 50 rows to remove NaNs created by rolling windows (e.g. SMA_50, Lags, etc.)
    # This leaves us with clean, complete data for modeling
    logger.info(f"Shape before dropping NaNs: {df_feat.shape}")
    df_feat = df_feat.dropna()
    logger.info(f"Shape after dropping NaNs: {df_feat.shape}")
    
    return df_feat
