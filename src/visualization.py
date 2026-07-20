import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from src.utils import get_logger

logger = get_logger("visualization")

# Apply a professional dark layout style to figures
DARK_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(17, 17, 17, 0.9)",
    "plot_bgcolor": "rgba(25, 25, 25, 1)",
    "font": {"color": "#E0E0E0", "family": "Inter, sans-serif"},
    "xaxis": {"gridcolor": "rgba(255, 255, 255, 0.1)", "zeroline": False},
    "yaxis": {"gridcolor": "rgba(255, 255, 255, 0.1)", "zeroline": False}
}

def plot_candlestick(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Generates an interactive candlestick chart with a volume bar chart, SMA lines, and Bollinger Bands.
    """
    logger.info(f"Generating Candlestick chart for {ticker}...")
    fig = make_subplots(
        rows=2, cols=1, 
        shared_xaxes=True, 
        vertical_spacing=0.08, 
        subplot_titles=(f"{ticker} Candlestick & Moving Averages", "Volume Traded"),
        row_heights=[0.75, 0.25]
    )
    
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Candlestick",
        opacity=0.95
    ), row=1, col=1)
    
    # SMAs and EMAs (if exist in df)
    for col, color in [("SMA_10", "#FF9800"), ("SMA_20", "#2196F3"), ("SMA_50", "#4CAF50"), ("EMA_20", "#E91E63")]:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col],
                mode="lines",
                name=col,
                line=dict(width=1.2, color=color)
            ), row=1, col=1)
            
    # Bollinger Bands (if exist in df)
    if "BB_high" in df.columns and "BB_low" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_high"],
            mode="lines",
            name="BB Upper",
            line=dict(width=0.8, color="#9C27B0", dash="dash")
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_low"],
            mode="lines",
            name="BB Lower",
            line=dict(width=0.8, color="#9C27B0", dash="dash"),
            fill="tonexty",
            fillcolor="rgba(156, 39, 176, 0.05)"
        ), row=1, col=1)
        
    # Volume Chart
    colors = ["#4CAF50" if close >= open_p else "#F44336" for close, open_p in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"],
        name="Volume",
        marker_color=colors,
        opacity=0.85
    ), row=2, col=1)
    
    # Update layout with custom aesthetics
    fig.update_layout(
        template=DARK_LAYOUT["template"],
        paper_bgcolor=DARK_LAYOUT["paper_bgcolor"],
        plot_bgcolor=DARK_LAYOUT["plot_bgcolor"],
        font=DARK_LAYOUT["font"],
        xaxis_rangeslider_visible=False,
        showlegend=True,
        height=650,
        margin=dict(l=30, r=30, t=50, b=30)
    )
    fig.update_xaxes(gridcolor=DARK_LAYOUT["xaxis"]["gridcolor"], zeroline=False)
    fig.update_yaxes(gridcolor=DARK_LAYOUT["yaxis"]["gridcolor"], zeroline=False)
    return fig

def plot_actual_vs_predicted(dates, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> go.Figure:
    """
    Generates a line plot comparing actual vs predicted prices.
    Takes the first step of multi-step predictions for comparison clarity.
    """
    logger.info(f"Generating Actual vs Predicted plot for {model_name}...")
    # For multi-step targets, extract the 1st step prediction (day t+1) for visualization
    y_t = y_true[:, 0] if len(y_true.shape) > 1 else y_true
    y_p = y_pred[:, 0] if len(y_pred.shape) > 1 else y_pred
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=y_t,
        mode="lines",
        name="Actual Close",
        line=dict(color="#2196F3", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=y_p,
        mode="lines",
        name=f"Predicted ({model_name})",
        line=dict(color="#FFC107", width=2, dash="dot")
    ))
    
    fig.update_layout(
        title=f"Actual vs Predicted Close Prices ({model_name})",
        template=DARK_LAYOUT["template"],
        paper_bgcolor=DARK_LAYOUT["paper_bgcolor"],
        plot_bgcolor=DARK_LAYOUT["plot_bgcolor"],
        font=DARK_LAYOUT["font"],
        height=400,
        xaxis=DARK_LAYOUT["xaxis"],
        yaxis=DARK_LAYOUT["yaxis"],
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(0,0,0,0)")
    )
    return fig

def plot_loss_curve(history) -> go.Figure:
    """
    Generates a line plot showing training loss vs validation loss (for LSTM).
    """
    fig = go.Figure()
    if hasattr(history, "history"):
        hist_dict = history.history
    else:
        hist_dict = history  # if passed as dict
        
    epochs = list(range(1, len(hist_dict["loss"]) + 1))
    
    fig.add_trace(go.Scatter(
        x=epochs, y=hist_dict["loss"],
        mode="lines+markers",
        name="Train Loss",
        line=dict(color="#FF5722", width=2)
    ))
    if "val_loss" in hist_dict:
        fig.add_trace(go.Scatter(
            x=epochs, y=hist_dict["val_loss"],
            mode="lines+markers",
            name="Val Loss",
            line=dict(color="#00BCD4", width=2)
        ))
        
    fig.update_layout(
        title="LSTM Neural Network Loss Curve",
        xaxis_title="Epoch",
        yaxis_title="Loss (MSE)",
        template=DARK_LAYOUT["template"],
        paper_bgcolor=DARK_LAYOUT["paper_bgcolor"],
        plot_bgcolor=DARK_LAYOUT["plot_bgcolor"],
        font=DARK_LAYOUT["font"],
        height=350,
        xaxis=DARK_LAYOUT["xaxis"],
        yaxis=DARK_LAYOUT["yaxis"]
    )
    return fig

def plot_prediction_curve(historical_dates, historical_prices, future_dates, future_preds, confidence_intervals=None, ticker: str = "") -> go.Figure:
    """
    Generates a line plot combining historical prices and multi-day future predictions with shaded confidence intervals.
    """
    logger.info("Generating prediction curve...")
    fig = go.Figure()
    
    # Historical data (show last 60 days for visual clarity)
    hist_show_len = min(60, len(historical_dates))
    fig.add_trace(go.Scatter(
        x=historical_dates[-hist_show_len:],
        y=historical_prices[-hist_show_len:],
        mode="lines+markers",
        name="Historical Close",
        line=dict(color="#9E9E9E", width=2)
    ))
    
    # Future prediction curve
    # Connect last historical point to first prediction point
    conn_dates = [historical_dates[-1]] + list(future_dates)
    conn_preds = [historical_prices[-1]] + list(future_preds)
    
    fig.add_trace(go.Scatter(
        x=conn_dates,
        y=conn_preds,
        mode="lines+markers",
        name="Forecasted Close",
        line=dict(color="#E91E63", width=2.5, dash="solid")
    ))
    
    # Confidence Intervals
    if confidence_intervals is not None:
        lower_bounds, upper_bounds = confidence_intervals
        # Connect last historical price to first bounds to have a continuous visual envelope
        conn_lower = [historical_prices[-1]] + list(lower_bounds)
        conn_upper = [historical_prices[-1]] + list(upper_bounds)
        
        # Upper bound
        fig.add_trace(go.Scatter(
            x=conn_dates, y=conn_upper,
            mode="lines",
            line=dict(width=0),
            showlegend=False
        ))
        # Lower bound with fill
        fig.add_trace(go.Scatter(
            x=conn_dates, y=conn_lower,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(233, 30, 99, 0.15)",
            name="95% Confidence Interval"
        ))
        
    fig.update_layout(
        title=f"{ticker} - Future Price Forecast ({len(future_dates)} Days)",
        xaxis_title="Date",
        yaxis_title="Stock Price ($)",
        template=DARK_LAYOUT["template"],
        paper_bgcolor=DARK_LAYOUT["paper_bgcolor"],
        plot_bgcolor=DARK_LAYOUT["plot_bgcolor"],
        font=DARK_LAYOUT["font"],
        height=450,
        xaxis=DARK_LAYOUT["xaxis"],
        yaxis=DARK_LAYOUT["yaxis"]
    )
    return fig

def plot_correlation_heatmap(df: pd.DataFrame, feature_cols: list) -> go.Figure:
    """
    Generates a correlation heatmap for the engineered features.
    """
    logger.info("Generating Correlation Heatmap...")
    corr_matrix = df[feature_cols].corr()
    
    fig = px.imshow(
        corr_matrix,
        x=feature_cols,
        y=feature_cols,
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title="Features Correlation Heatmap"
    )
    
    fig.update_layout(
        template=DARK_LAYOUT["template"],
        paper_bgcolor=DARK_LAYOUT["paper_bgcolor"],
        plot_bgcolor=DARK_LAYOUT["plot_bgcolor"],
        font=DARK_LAYOUT["font"],
        height=500,
        margin=dict(l=50, r=20, t=50, b=50)
    )
    return fig

def plot_feature_importance(df_importance: pd.DataFrame) -> go.Figure:
    """
    Generates a bar chart showing Random Forest feature importances.
    """
    # Take top 15 features for readability
    df_plot = df_importance.head(15).sort_values(by="Importance", ascending=True)
    
    fig = px.bar(
        df_plot,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Random Forest Feature Importance (Top 15)",
        color="Importance",
        color_continuous_scale="Viridis"
    )
    
    fig.update_layout(
        template=DARK_LAYOUT["template"],
        paper_bgcolor=DARK_LAYOUT["paper_bgcolor"],
        plot_bgcolor=DARK_LAYOUT["plot_bgcolor"],
        font=DARK_LAYOUT["font"],
        height=400,
        showlegend=False,
        coloraxis_showscale=False
    )
    return fig

def plot_distributions(df: pd.DataFrame, col: str = "Daily_Return") -> go.Figure:
    """
    Generates a histogram with a distribution line and boxplot side-by-side.
    """
    fig = make_subplots(
        rows=1, cols=2, 
        subplot_titles=("Histogram & Distribution", "Box Plot"),
        column_widths=[0.6, 0.4]
    )
    
    # Histogram
    fig.add_trace(go.Histogram(
        x=df[col],
        name="Frequency",
        marker_color="#00E676",
        opacity=0.75,
        nbinsx=40
    ), row=1, col=1)
    
    # Box plot
    fig.add_trace(go.Box(
        y=df[col],
        name=col,
        marker_color="#2979FF"
    ), row=1, col=2)
    
    fig.update_layout(
        title=f"Distribution of {col}",
        template=DARK_LAYOUT["template"],
        paper_bgcolor=DARK_LAYOUT["paper_bgcolor"],
        plot_bgcolor=DARK_LAYOUT["plot_bgcolor"],
        font=DARK_LAYOUT["font"],
        height=350,
        showlegend=False
    )
    return fig

def plot_residual_analysis(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """
    Generates a residual plot and error distribution histogram side-by-side.
    """
    # Extract first step predictions for residuals
    y_t = y_true[:, 0] if len(y_true.shape) > 1 else y_true.flatten()
    y_p = y_pred[:, 0] if len(y_pred.shape) > 1 else y_pred.flatten()
    
    residuals = y_t - y_p
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Residuals vs Predicted", "Error Distribution"),
        column_widths=[0.55, 0.45]
    )
    
    # Scatter Plot Residuals vs Fitted
    fig.add_trace(go.Scatter(
        x=y_p, y=residuals,
        mode="markers",
        name="Residuals",
        marker=dict(color="#FFD600", opacity=0.7)
    ), row=1, col=1)
    # Add zero residual line
    fig.add_trace(go.Scatter(
        x=[y_p.min(), y_p.max()], y=[0, 0],
        mode="lines",
        name="Zero Error",
        line=dict(color="#F44336", width=1.5, dash="dash")
    ), row=1, col=1)
    
    # Error distribution histogram
    fig.add_trace(go.Histogram(
        x=residuals,
        name="Error Dist",
        marker_color="#00DFFC",
        opacity=0.8,
        nbinsx=30
    ), row=1, col=2)
    
    fig.update_layout(
        title="Model Residual Analysis (Day t+1 Predictions)",
        template=DARK_LAYOUT["template"],
        paper_bgcolor=DARK_LAYOUT["paper_bgcolor"],
        plot_bgcolor=DARK_LAYOUT["plot_bgcolor"],
        font=DARK_LAYOUT["font"],
        height=350,
        showlegend=False
    )
    return fig
