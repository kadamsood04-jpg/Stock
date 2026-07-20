import os
import sys
import json
import time
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Add the project root directory to the python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from src.preprocessing import download_stock_data, clean_data, prepare_splits, scale_features
from src.feature_engineering import create_features_pipeline
from src.model_training import (
    prepare_ml_data, 
    prepare_lstm_data, 
    train_linear_regression, 
    train_random_forest, 
    train_lstm
)
from src.evaluation import (
    evaluate_predictions, 
    compare_models, 
    get_rf_feature_importance, 
    explain_with_shap, 
    explain_with_lime
)
from src.visualization import (
    plot_candlestick, 
    plot_actual_vs_predicted, 
    plot_loss_curve, 
    plot_prediction_curve, 
    plot_correlation_heatmap, 
    plot_feature_importance, 
    plot_distributions, 
    plot_residual_analysis
)
from src.utils import (
    save_model_joblib, 
    save_model_pickle, 
    save_lstm_model, 
    load_model_joblib, 
    load_lstm_model, 
    load_prediction_history
)

# Streamlit Page Config
st.set_page_config(
    page_title="Stock Price Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Custom Dark CSS for Rich Aesthetics
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background-color: #0b0c10;
        color: #c5c6c7;
    }
    
    /* Sleek Card Styling */
    .metric-card {
        background: rgba(31, 40, 51, 0.45);
        border: 1px solid rgba(102, 252, 241, 0.2);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(5px);
        margin-bottom: 20px;
    }
    
    .metric-title {
        font-size: 0.9rem;
        color: #66fcf1;
        font-weight: 600;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .metric-value {
        font-size: 1.8rem;
        color: #ffffff;
        font-weight: 700;
    }
    
    .metric-best {
        border-color: #66fcf1 !important;
        background: rgba(102, 252, 241, 0.05) !important;
    }
    
    /* Styled Buttons */
    .stButton>button {
        background-color: #66fcf1;
        color: #0b0c10;
        font-weight: 600;
        border-radius: 8px;
        border: none;
        transition: all 0.3s ease;
        width: 100%;
        padding: 10px;
    }
    
    .stButton>button:hover {
        background-color: #45f3e5;
        box-shadow: 0 0 15px rgba(102, 252, 241, 0.4);
        transform: translateY(-2px);
    }
    
    /* Tab formatting */
    .stTabs [data-baseweb="tab-list"] {
        gap: 15px;
        background-color: rgba(31, 40, 51, 0.3);
        padding: 10px;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: #8f9aa3;
        font-weight: 600;
        background-color: transparent;
        border: none;
    }
    
    .stTabs [aria-selected="true"] {
        color: #66fcf1 !important;
        border-bottom-color: #66fcf1 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

def get_forecast_dates(start_date, days):
    dates = []
    current_date = start_date
    while len(dates) < days:
        current_date += timedelta(days=1)
        if current_date.weekday() < 5:
            dates.append(current_date)
    return dates

def get_prediction_ci(model_name, ticker, horizon, predictions):
    """Calculates 95% Confidence Intervals using residuals from training metrics."""
    try:
        comparison_file = os.path.join(config.MODELS_DIR, f"{ticker}_{horizon}_{config.METRICS_FILE}")
        if os.path.exists(comparison_file):
            with open(comparison_file, "r") as f:
                metrics_list = json.load(f)
            
            # Find RMSE for this model
            rmse = None
            for row in metrics_list:
                if row.get("Model") == model_name:
                    rmse = row.get("RMSE")
                    break
                    
            if rmse is not None:
                # Confidence interval spreads linearly over time as forecast error accumulates
                # std_error(t) = rmse * sqrt(t)
                ci_envelope = np.array([rmse * np.sqrt(t + 1) for t in range(horizon)])
                lower_bounds = predictions - 1.96 * ci_envelope
                upper_bounds = predictions + 1.96 * ci_envelope
                return lower_bounds, upper_bounds
    except Exception:
        pass
    # Fallback to a fixed variance calculation
    std_dev = np.std(predictions) if len(predictions) > 1 else predictions[0] * 0.05
    lower_bounds = predictions - 1.96 * std_dev
    upper_bounds = predictions + 1.96 * std_dev
    return lower_bounds, upper_bounds

# =====================================================================
# SIDEBAR CONTROLS
# =====================================================================
st.sidebar.image("https://img.icons8.com/nolan/96/combo-chart.png", width=80)
st.sidebar.title("Configuration Panel")

ticker_input = st.sidebar.text_input("Enter Ticker Symbol", value="AAPL")
ticker = ticker_input.upper().strip()

st.sidebar.subheader("Dataset Parameters")
period_choice = st.sidebar.selectbox(
    "Historical Data Range",
    options=["1 year", "3 years", "5 years", "10 years"],
    index=2
)

horizon = st.sidebar.selectbox(
    "Prediction Horizon (Days)",
    options=[7, 15, 30, 60, 90],
    index=2
)

# Sidebar Action: Refresh stock data
download_clicked = st.sidebar.button("Fetch Latest Market Data")

# Session state initialization to prevent double downloads
if "df_raw" not in st.session_state or download_clicked:
    with st.spinner("Downloading data from yfinance..."):
        try:
            df_raw = download_stock_data(ticker, period_choice)
            st.session_state["df_raw"] = df_raw
            st.session_state["ticker"] = ticker
            st.session_state["period"] = period_choice
            
            # Clean and Feature Engineer immediately
            df_cleaned = clean_data(df_raw)
            df_features = create_features_pipeline(df_cleaned)
            st.session_state["df_features"] = df_features
            st.session_state["data_loaded"] = True
            st.sidebar.success(f"Loaded {len(df_raw)} rows for {ticker}!")
        except Exception as e:
            st.sidebar.error(f"Download failed: {str(e)}")
            st.session_state["data_loaded"] = False

# Make sure we have data loaded
if st.session_state.get("data_loaded", False):
    df_features = st.session_state["df_features"]
    df_raw = st.session_state["df_raw"]
else:
    st.warning("Please download a valid stock ticker data from the sidebar configuration panel to begin.")
    st.stop()

# =====================================================================
# MAIN DASHBOARD PAGE
# =====================================================================
st.title(f"📈 Stock Price Prediction & Analysis Dashboard: {ticker}")
st.write("A production-grade Deep Learning & Machine Learning platform for forecasting equities.")

# Create main tab layout
tabs = st.tabs([
    "🏠 System Home", 
    "📊 Exploratory Data Analysis", 
    "⚙️ Model Training", 
    "🔮 Future Forecasting", 
    "🧠 Model Explainability"
])

# ---------------------------------------------------------------------
# TAB 1: SYSTEM HOME
# ---------------------------------------------------------------------
with tabs[0]:
    st.header("Project Overview & Architecture")
    
    col1, col2 = st.columns([0.6, 0.4])
    
    with col1:
        st.markdown(
            """
            This platform implements a machine learning system designed to predict stock closing price trajectories.
            It integrates classic statistical methods, optimized ensemble models, and deep recurrent neural networks to
            provide a comparative framework for stock price forecasting.
            
            ### High-Level Features:
            - **Live Data Ingestion**: Uses `yfinance` to scrape historical equity prices, volumes, and corporate actions.
            - **Robust Data Pipeline**: Auto-corrects missing inputs, handles corporate anomalies, and caps outliers via a rolling z-score.
            - **Technical Analysis (TA) Indication**: Engineers indicators across trend, momentum, volatility, and lags (SMA, EMA, RSI, MACD, Bollinger Bands).
            - **Multi-Model Pipeline**:
              1. **Linear Regression**: Classic baseline.
              2. **Random Forest Regressor**: Tuned via RandomSearchCV.
              3. **LSTM Neural Network**: Deep learning sequence learning.
            - **Explainable AI (XAI)**: SHAP values and LIME local feature explanations to demystify neural decisions.
            """
        )
        
        # Display key summary metrics for stock
        last_date = df_features.index[-1].strftime("%Y-%m-%d")
        last_price = df_features["Close"].iloc[-1]
        vol = df_features["Volume"].iloc[-1]
        
        st.subheader("Latest Historical Snapshot")
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Last Date</div><div class="metric-value" style="font-size:1.2rem">{last_date}</div></div>',
                unsafe_allow_html=True
            )
        with sc2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Closing Price</div><div class="metric-value">${last_price:.2f}</div></div>',
                unsafe_allow_html=True
            )
        with sc3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Volume</div><div class="metric-value">{vol:,.0f}</div></div>',
                unsafe_allow_html=True
            )
            
    with col2:
        st.subheader("System Workflow")
        # Mermaid Workflow diagram
        st.markdown(
            """
            ```mermaid
            graph TD
                A[yfinance API] -->|Download Raw Data| B(Data Cleaning & Preprocessing)
                B -->|Handle Outliers & NaNs| C(Feature Engineering)
                C -->|Add TA Indicators & Lags| D(MinMax Feature Scaling)
                D -->|X, Y Matrix Splits| E{Model Training Pipeline}
                E -->|Omit Future Target| F[Linear Regression]
                E -->|GridSearchCV Tuning| G[Random Forest]
                E -->|64-32 LSTM Stack| H[LSTM Network]
                F & G & H -->|Compute Metrics| I(Model Comparison & Best Highlight)
                G -->|Global SHAP & Local LIME| J[Explainability Engine]
            ```
            """
        )

# ---------------------------------------------------------------------
# TAB 2: EXPLORATORY DATA ANALYSIS (EDA)
# ---------------------------------------------------------------------
with tabs[1]:
    st.header("Exploratory Data Analysis Dashboard")
    
    # 1. Candlestick Chart
    st.subheader("Interactive Candlestick & Volume Chart")
    st.plotly_chart(plot_candlestick(df_features, ticker), use_container_width=True)
    
    # 2. Daily returns & Distributions
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Daily Returns Distribution Analysis")
        st.plotly_chart(plot_distributions(df_features, "Daily_Return"), use_container_width=True)
    with col2:
        st.subheader("Features Correlation Heatmap")
        st.plotly_chart(plot_correlation_heatmap(df_features, config.FEATURE_COLS), use_container_width=True)
        
    # 3. Descriptive Statistics
    st.subheader("Engineered Dataset Statistics")
    st.dataframe(df_features.describe(), use_container_width=True)

# ---------------------------------------------------------------------
# TAB 3: MODEL TRAINING
# ---------------------------------------------------------------------
with tabs[2]:
    st.header("Model Training & Hyperparameter Tuning")
    
    # Trigger model training inside the dashboard
    st.write("Train or retrain Linear Regression, Random Forest (with RandomizedSearchCV), and LSTM neural networks on the current dataset.")
    
    epochs_input = st.slider("LSTM Epochs", min_value=5, max_value=50, value=15, step=5)
    tune_rf_check = st.checkbox("Perform Random Forest Hyperparameter Tuning", value=True)
    
    train_clicked = st.button("🚀 Execute Training Pipeline")
    
    # Check if models are already trained to offer loading
    scaler_X_file = f"{ticker}_{horizon}_scaler_X.joblib"
    scaler_y_file = f"{ticker}_{horizon}_scaler_y.joblib"
    comparison_file = os.path.join(config.MODELS_DIR, f"{ticker}_{horizon}_{config.METRICS_FILE}")
    
    models_trained = os.path.exists(os.path.join(config.MODELS_DIR, scaler_X_file)) and os.path.exists(comparison_file)
    
    if train_clicked:
        status_container = st.container()
        with status_container:
            st.info("Initiating training sequence...")
            
            features_list = config.FEATURE_COLS
            save_model_joblib(features_list, f"{ticker}_{horizon}_{config.FEATURE_LIST_FILE}")
            
            # Split Data
            train_df, test_df = prepare_splits(df_features, test_size=config.TEST_SIZE)
            
            # Scale Data
            train_scaled_X, test_scaled_X, train_scaled_y, test_scaled_y, scaler_X, scaler_y = scale_features(
                train_df, test_df, features_list
            )
            save_model_joblib(scaler_X, f"{ticker}_{horizon}_scaler_X.joblib")
            save_model_joblib(scaler_y, f"{ticker}_{horizon}_scaler_y.joblib")
            
            # Prepare ML data
            X_train_ml, y_train_ml, _ = prepare_ml_data(train_scaled_X, train_scaled_y, horizon)
            X_test_ml, y_test_ml, _ = prepare_ml_data(test_scaled_X, test_scaled_y, horizon)
            
            # Prepare LSTM data
            X_train_lstm, y_train_lstm, _ = prepare_lstm_data(train_scaled_X, train_scaled_y, horizon, config.LSTM_LOOKBACK)
            X_test_lstm, y_test_lstm, _ = prepare_lstm_data(test_scaled_X, test_scaled_y, horizon, config.LSTM_LOOKBACK)
            
            results = {}
            
            # A. Linear Regression
            st.text("Training Linear Regression baseline...")
            start = time.time()
            lr_model = train_linear_regression(X_train_ml, y_train_ml)
            train_time = time.time() - start
            
            start = time.time()
            y_pred_lr = lr_model.predict(X_test_ml)
            predict_time = time.time() - start
            
            y_test_ml_inv = scaler_y.inverse_transform(y_test_ml)
            y_pred_lr_inv = scaler_y.inverse_transform(y_pred_lr)
            
            lr_metrics = evaluate_predictions(y_test_ml_inv, y_pred_lr_inv)
            results["Linear Regression"] = {
                "metrics": lr_metrics,
                "train_time": train_time,
                "predict_time": predict_time
            }
            save_model_joblib(lr_model, f"{ticker}_{horizon}_linear_regression.joblib")
            
            # B. Random Forest
            st.text("Training Random Forest and tuning...")
            start = time.time()
            rf_model = train_random_forest(X_train_ml, y_train_ml, tune=tune_rf_check)
            train_time = time.time() - start
            
            start = time.time()
            y_pred_rf = rf_model.predict(X_test_ml)
            predict_time = time.time() - start
            
            y_pred_rf_inv = scaler_y.inverse_transform(y_pred_rf)
            
            rf_metrics = evaluate_predictions(y_test_ml_inv, y_pred_rf_inv)
            results["Random Forest"] = {
                "metrics": rf_metrics,
                "train_time": train_time,
                "predict_time": predict_time
            }
            save_model_joblib(rf_model, f"{ticker}_{horizon}_random_forest.joblib")
            save_model_pickle(rf_model, f"{ticker}_{horizon}_random_forest.pkl")
            
            # C. LSTM
            st.text("Training LSTM Neural Network (can take a minute)...")
            start = time.time()
            lstm_model, lstm_history = train_lstm(
                X_train_lstm, y_train_lstm,
                lookback=config.LSTM_LOOKBACK,
                num_features=len(features_list),
                horizon=horizon,
                epochs=epochs_input
            )
            train_time = time.time() - start
            
            start = time.time()
            y_pred_lstm = lstm_model.predict(X_test_lstm)
            predict_time = time.time() - start
            
            y_test_lstm_inv = scaler_y.inverse_transform(y_test_lstm)
            y_pred_lstm_inv = scaler_y.inverse_transform(y_pred_lstm)
            
            lstm_metrics = evaluate_predictions(y_test_lstm_inv, y_pred_lstm_inv)
            results["LSTM"] = {
                "metrics": lstm_metrics,
                "train_time": train_time,
                "predict_time": predict_time
            }
            save_lstm_model(lstm_model, f"{ticker}_{horizon}_lstm.h5")
            
            # Save LSTM history
            history_dict = lstm_history.history
            history_file = os.path.join(config.MODELS_DIR, f"{ticker}_{horizon}_lstm_history.json")
            with open(history_file, "w") as f:
                json.dump(history_dict, f)
                
            # Compile compare table
            df_compare = compare_models(results)
            df_compare.to_json(comparison_file, orient="records", indent=4)
            st.session_state["lstm_history"] = history_dict
            
            st.success("Training sequence finished successfully!")
            st.rerun()

    # If already trained, display saved results
    if models_trained:
        st.subheader("Model Performance Comparison")
        
        with open(comparison_file, "r") as f:
            compare_data = json.load(f)
        df_compare = pd.DataFrame(compare_data)
        
        # Highlight best model based on RMSE
        best_idx = df_compare["RMSE"].idxmin()
        best_model_name = df_compare.loc[best_idx]["Model"]
        
        # Display metric summaries in cards
        mc1, mc2, mc3 = st.columns(3)
        for idx, row in df_compare.iterrows():
            m_name = row["Model"]
            rmse_v = row["RMSE"]
            r2_v = row["R2 Score"]
            is_best = (m_name == best_model_name)
            card_class = "metric-card metric-best" if is_best else "metric-card"
            best_tag = " ⭐ BEST (Min RMSE)" if is_best else ""
            
            col_to_use = mc1 if idx == 0 else (mc2 if idx == 1 else mc3)
            with col_to_use:
                col_to_use.markdown(
                    f"""
                    <div class="{card_class}">
                        <div class="metric-title">{m_name}{best_tag}</div>
                        <div class="metric-value" style="font-size:1.4rem">RMSE: ${rmse_v:.2f}</div>
                        <div style="font-size:0.85rem; color:#8f9aa3; margin-top:5px;">R² Score: {r2_v:.4f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
        # Comparison Table
        st.dataframe(df_compare, use_container_width=True)
        
        # Visual Diagnostic Curves
        col1, col2 = st.columns(2)
        with col1:
            # Try to load LSTM loss curve
            history_file = os.path.join(config.MODELS_DIR, f"{ticker}_{horizon}_lstm_history.json")
            if os.path.exists(history_file):
                with open(history_file, "r") as f:
                    hist_dict = json.load(f)
                st.plotly_chart(plot_loss_curve(hist_dict), use_container_width=True)
            else:
                st.info("No LSTM training history available for plotting.")
        with col2:
            # Load test datasets and scalers to compute residuals for residual analysis
            try:
                scaler_X = load_model_joblib(scaler_X_file)
                scaler_y = load_model_joblib(scaler_y_file)
                features_list = load_model_joblib(f"{ticker}_{horizon}_{config.FEATURE_LIST_FILE}")
                rf_model = load_model_joblib(f"{ticker}_{horizon}_random_forest.joblib")
                
                train_df, test_df = prepare_splits(df_features, test_size=config.TEST_SIZE)
                test_scaled_X = pd.DataFrame(scaler_X.transform(test_df[features_list]), columns=features_list, index=test_df.index)
                test_scaled_y = pd.Series(scaler_y.transform(test_df[["Close"]]).flatten(), index=test_df.index, name="Close")
                
                X_test_ml, y_test_ml, _ = prepare_ml_data(test_scaled_X, test_scaled_y, horizon)
                y_pred_rf = rf_model.predict(X_test_ml)
                
                y_test_ml_inv = scaler_y.inverse_transform(y_test_ml)
                y_pred_rf_inv = scaler_y.inverse_transform(y_pred_rf)
                
                st.plotly_chart(plot_residual_analysis(y_test_ml_inv, y_pred_rf_inv), use_container_width=True)
            except Exception as e:
                st.info(f"Could not compute live residual analysis: {str(e)}")
    else:
        st.warning("Models have not been trained yet for this ticker and prediction horizon. Click the 'Execute Training Pipeline' button above to train models.")

# ---------------------------------------------------------------------
# TAB 4: FUTURE FORECASTING
# ---------------------------------------------------------------------
with tabs[3]:
    st.header("Future Price Forecasting Engine")
    
    if models_trained:
        st.write(f"Generate future price forecasts for {ticker} over the selected horizon of {horizon} days.")
        
        # Select model to forecast
        model_forecast_choice = st.selectbox(
            "Select Forecasting Model",
            options=["Random Forest", "Linear Regression", "LSTM"]
        )
        
        # Load components
        features_list = load_model_joblib(f"{ticker}_{horizon}_{config.FEATURE_LIST_FILE}")
        scaler_X = load_model_joblib(scaler_X_file)
        scaler_y = load_model_joblib(scaler_y_file)
        
        # Prepare forecasting input features
        scaled_features_df = pd.DataFrame(
            scaler_X.transform(df_features[features_list]),
            columns=features_list,
            index=df_features.index
        )
        
        last_date = df_features.index[-1]
        last_price = df_features["Close"].iloc[-1]
        
        forecast_dates = get_forecast_dates(last_date, horizon)
        
        predictions_raw = None
        
        # Predict using selected model
        if model_forecast_choice == "Linear Regression":
            model = load_model_joblib(f"{ticker}_{horizon}_linear_regression.joblib")
            if model is not None:
                X_forecast = scaled_features_df.iloc[-1].values.reshape(1, -1)
                predictions_raw = model.predict(X_forecast)
                
        elif model_forecast_choice == "Random Forest":
            model = load_model_joblib(f"{ticker}_{horizon}_random_forest.joblib")
            if model is not None:
                X_forecast = scaled_features_df.iloc[-1].values.reshape(1, -1)
                predictions_raw = model.predict(X_forecast)
                
        elif model_forecast_choice == "LSTM":
            model = load_lstm_model(f"{ticker}_{horizon}_lstm.h5")
            if model is not None:
                lookback = model.input_shape[1]
                X_forecast_seq = scaled_features_df.iloc[-lookback:].values.reshape(1, lookback, -1)
                predictions_raw = model.predict(X_forecast_seq)
                
        if predictions_raw is not None:
            predictions_inv = scaler_y.inverse_transform(predictions_raw).flatten()
            
            # Confidence Intervals
            lower_bounds, upper_bounds = get_prediction_ci(
                model_forecast_choice, ticker, horizon, predictions_inv
            )
            
            # Prediction Graph
            fig_forecast = plot_prediction_curve(
                df_features.index, df_features["Close"].values,
                forecast_dates, predictions_inv,
                confidence_intervals=(lower_bounds, upper_bounds),
                ticker=ticker
            )
            st.plotly_chart(fig_forecast, use_container_width=True)
            
            # Forecast Table
            forecast_df = pd.DataFrame({
                "Date": [d.strftime("%Y-%m-%d") for d in forecast_dates],
                "Forecasted Price ($)": np.round(predictions_inv, 2),
                "Lower Bound (95% CI) ($)": np.round(lower_bounds, 2),
                "Upper Bound (95% CI) ($)": np.round(upper_bounds, 2)
            })
            
            col1, col2 = st.columns([0.6, 0.4])
            with col1:
                st.subheader("Forecast Data Table")
                st.dataframe(forecast_df, use_container_width=True)
            with col2:
                st.subheader("Data Export & History")
                
                # CSV Download
                csv_data = forecast_df.to_csv(index=False)
                st.download_button(
                    label="📥 Export Forecast to CSV",
                    data=csv_data,
                    file_name=f"{ticker}_{horizon}_days_forecast_{model_forecast_choice.replace(' ', '_')}.csv",
                    mime="text/csv"
                )
                
                # Show prediction history log
                st.markdown("### Forecast Search Audit History")
                history = load_prediction_history()
                if history:
                    history_filtered = [h for h in history if h["ticker"] == ticker]
                    if history_filtered:
                        hist_df = pd.DataFrame([
                            {
                                "Query Date": datetime.fromisoformat(h["timestamp"]).strftime("%Y-%m-%d %H:%M"),
                                "Horizon": f"{h['horizon']} Days",
                                "LSTM Min Forecast": f"${h['predictions'].get('LSTM', {}).get('min_forecast', 0.0):.2f}" if 'LSTM' in h['predictions'] else 'N/A',
                                "RF Min Forecast": f"${h['predictions'].get('Random Forest', {}).get('min_forecast', 0.0):.2f}" if 'Random Forest' in h['predictions'] else 'N/A'
                            } for h in history_filtered
                        ])
                        st.dataframe(hist_df.head(5), use_container_width=True)
                    else:
                        st.info("No queries found in logs for this ticker.")
                else:
                    st.info("No queries logged in the audit history.")
        else:
            st.error(f"Failed to load the model file for {model_forecast_choice}. Try retraining.")
    else:
        st.warning("Forecasting requires pre-trained models. Please complete the 'Model Training' pipeline first.")

# ---------------------------------------------------------------------
# TAB 5: MODEL EXPLAINABILITY
# ---------------------------------------------------------------------
with tabs[4]:
    st.header("Explainable AI (XAI) Dashboard")
    st.write("Understand the drivers behind Random Forest predictions using feature importance values, SHAP summary plots, and interactive LIME instances.")
    
    if models_trained:
        rf_model = load_model_joblib(f"{ticker}_{horizon}_random_forest.joblib")
        features_list = load_model_joblib(f"{ticker}_{horizon}_{config.FEATURE_LIST_FILE}")
        scaler_X = load_model_joblib(scaler_X_file)
        scaler_y = load_model_joblib(scaler_y_file)
        
        train_df, test_df = prepare_splits(df_features, test_size=config.TEST_SIZE)
        train_scaled_X = pd.DataFrame(scaler_X.transform(train_df[features_list]), columns=features_list, index=train_df.index)
        train_scaled_y = pd.Series(scaler_y.transform(train_df[["Close"]]).flatten(), index=train_df.index, name="Close")
        test_scaled_X = pd.DataFrame(scaler_X.transform(test_df[features_list]), columns=features_list, index=test_df.index)
        test_scaled_y = pd.Series(scaler_y.transform(test_df[["Close"]]).flatten(), index=test_df.index, name="Close")
        
        X_train_ml, y_train_ml, _ = prepare_ml_data(train_scaled_X, train_scaled_y, horizon)
        X_test_ml, y_test_ml, _ = prepare_ml_data(test_scaled_X, test_scaled_y, horizon)
        
        # 1. Feature Importance Plot
        st.subheader("Global Feature Importance (Gini Importance)")
        df_imp = get_rf_feature_importance(rf_model, features_list)
        st.plotly_chart(plot_feature_importance(df_imp), use_container_width=True)
        
        # 2. SHAP Values Plot
        st.subheader("Global Model Explanations (SHAP Summary)")
        st.write("SHAP values quantify how much each indicator moves the forecasted closing price relative to the average historical prediction.")
        
        with st.spinner("Calculating SHAP summary plot..."):
            shap_values, explainer, X_sample = explain_with_shap(rf_model, X_train_ml, X_test_ml, features_list, sample_size=30)
            
            if shap_values is not None and len(shap_values) > 0:
                fig, ax = plt.subplots(figsize=(10, 4))
                # For multi-output models, shap_values is a list. Use the first output (Horizon t+1)
                shap_values_to_plot = shap_values[0] if isinstance(shap_values, list) else shap_values
                
                # Check shapes match
                if shap_values_to_plot.shape == X_sample.shape:
                    shap.summary_plot(shap_values_to_plot, X_sample, feature_names=features_list, show=False)
                    plt.tight_layout()
                    st.pyplot(fig)
                else:
                    st.info("SHAP values shape mismatch. Skipping summary plot rendering.")
            else:
                st.info("SHAP summary plot is unavailable for this model configuration.")
                
        # 3. LIME Explanations
        st.subheader("Local Instance Explanation (LIME)")
        st.write("Inspect how the model weighed indicators for the latest day in the dataset to predict the immediate closing direction.")
        
        with st.spinner("Generating local LIME explanation..."):
            exp, lime_explainer = explain_with_lime(rf_model, X_train_ml, X_test_ml, features_list, instance_idx=-1)
            if exp is not None:
                html_data = exp.as_html()
                components.html(html_data, height=500, scrolling=True)
            else:
                st.info("LIME local explanation is unavailable.")
    else:
        st.warning("Explainability requires pre-trained models. Please complete the 'Model Training' pipeline first.")
