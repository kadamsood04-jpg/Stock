import os
import sys
import numpy as np
import pandas as pd
import pytest

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import clean_data, prepare_splits
from src.feature_engineering import create_features_pipeline, add_lag_features
from src.evaluation import evaluate_predictions, compute_mape

def test_clean_data():
    # Construct a mock dataframe with missing values, duplicate indexes, and outliers
    dates = pd.date_range(start="2026-01-01", periods=30)
    # Create duplicate index
    index = list(dates[:-1]) + [dates[-2]]
    
    # Setup values with an outlier spike at index 15
    closes = [float(10 + i % 5) for i in range(30)]
    closes[15] = 1000.0  # Huge outlier
    
    opens = [float(10 + i % 5) for i in range(30)]
    opens[5] = np.nan  # Missing value
    
    df = pd.DataFrame({
        "Open": opens,
        "High": [float(12 + i % 5) for i in range(30)],
        "Low": [float(8 + i % 5) for i in range(30)],
        "Close": closes,
        "Adj Close": closes,
        "Volume": [float(100 + i * 10) for i in range(30)]
    }, index=index)
    
    cleaned_df = clean_data(df)
    
    # Assertions
    assert not cleaned_df.index.duplicated().any(), "Duplicate indices should be removed"
    assert cleaned_df.isnull().sum().sum() == 0, "Missing values should be imputed"
    # The outlier (1000.0) should be capped to a rolling z-score limit
    assert cleaned_df["Close"].max() < 1000.0, "Outliers should be capped"

def test_feature_engineering():
    # We need at least 60 rows to calculate SMA_50 and lookbacks cleanly without dropping everything
    dates = pd.date_range(start="2026-01-01", periods=65)
    df = pd.DataFrame({
        "Open": np.linspace(100, 165, 65),
        "High": np.linspace(105, 170, 65),
        "Low": np.linspace(95, 160, 65),
        "Close": np.linspace(100, 165, 65),
        "Adj Close": np.linspace(100, 165, 65),
        "Volume": np.linspace(1000, 1065, 65)
    }, index=dates)
    
    # Clean first
    cleaned = clean_data(df)
    
    # Run features pipeline
    df_feat = create_features_pipeline(cleaned)
    
    # Check that required columns are in output
    required_indicators = [
        "SMA_10", "SMA_20", "SMA_50", "EMA_20", "RSI", 
        "MACD", "MACD_signal", "BB_high", "BB_low", 
        "Daily_Return", "Volatility", "Lag_1", "Lag_2", "Lag_3", 
        "Rolling_Mean_7", "Rolling_Std_7"
    ]
    for ind in required_indicators:
        assert ind in df_feat.columns, f"Indicator {ind} is missing from feature engineered columns"
        
    assert df_feat.isnull().sum().sum() == 0, "No NaNs should remain in the pipeline features dataset"

def test_splits():
    dates = pd.date_range(start="2026-01-01", periods=100)
    df = pd.DataFrame({"Close": np.linspace(10, 110, 100)}, index=dates)
    
    train_df, test_df = prepare_splits(df, test_size=0.2)
    
    assert len(train_df) == 80, "Train size should be 80%"
    assert len(test_df) == 20, "Test size should be 20%"
    assert train_df.index[-1] < test_df.index[0], "Split must be strictly chronological (train before test)"

def test_evaluation_metrics():
    y_true = np.array([[10.0, 12.0], [15.0, 17.0]])
    y_pred = np.array([[10.5, 11.5], [14.0, 17.5]])
    
    metrics = evaluate_predictions(y_true, y_pred)
    
    assert "RMSE" in metrics
    assert "MAE" in metrics
    assert "R2" in metrics
    assert "MAPE" in metrics
    assert "MSE" in metrics
    
    # Check simple values
    assert metrics["MSE"] == 0.4375 # ((0.5^2 + 0.5^2 + 1.0^2 + 0.5^2)/4) = (0.25+0.25+1.0+0.25)/4 = 1.75/4 = 0.4375
    # Wait, let's verify math:
    # errors: [0.5, -0.5, -1.0, 0.5] -> squared: [0.25, 0.25, 1.0, 0.25] -> sum: 1.75 -> mean: 0.4375
    # Since metrics evaluates on flat array:
    # yes, mean squared error of [0.5, -0.5, -1.0, 0.5] is 0.4375.
    assert np.isclose(metrics["MSE"], 0.4375)
    assert np.isclose(metrics["MAE"], 0.625) # (0.5+0.5+1.0+0.5)/4 = 2.5/4 = 0.625
