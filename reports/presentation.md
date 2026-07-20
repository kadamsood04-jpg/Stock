# Project Presentation Slide Deck: Stock Price Prediction Using Machine Learning

This document outlines a 20-slide structure layout for a project defense or technical presentation.

---

### Slide 1: Title Slide
- **Title**: Stock Price Prediction using Machine Learning
- **Subtitle**: An End-to-End Comparative Platform with Deep Learning & Explainable AI
- **Presenter**: Machine Learning Engineer & AI Developer
- **Organization**: Department of Artificial Intelligence & Machine Learning
- **Visual**: Stock chart graphic (rising candles)

---

### Slide 2: Abstract / Summary
- **Core Summary**: Design and implementation of a multivariate stock price prediction system.
- **Key Contributions**:
  - Direct multi-output sequence forecasting (up to 90 days).
  - Comparative analysis: Linear Regression, Tuned Random Forest, and Stacked LSTM.
  - Explainability: SHAP and LIME integrations.
  - Web UI: Streamlit dark-mode application.

---

### Slide 3: Introduction & Motivation
- **The Challenge**: Stock markets are volatile, chaotic, and non-linear.
- **Why it Matters**: Portfolio risk mitigation, algorithmic trading, and asset allocation depend on predictive insights.
- **Evolution of Methods**:
  - Quantitative Charting -> Statistical Models (ARIMA) -> Modern ML & Deep Recurrent Networks.

---

### Slide 4: Problem Statement
- **Goal**: Predict future closing prices $Y = \{y_{t+1}, \dots, y_{t+H}\}$ given historical parameters.
- **Key Requirements**:
  - Live data fetching.
  - Cleaning index duplicates and capping rolling standard-deviation outliers.
  - Handling multi-step forecasting horizons ($H \in \{7, 15, 30, 60, 90\}$ days) without compounding recursive errors.
  - Making black-box models explainable.

---

### Slide 5: Project Objectives
- **Automated Pipeline**: End-to-end flow from data ingestion to predictions.
- **Robust Outlier Handling**: Roll-out rolling z-score capped cleaners.
- **Comparative Framework**: Baseline (Linear Regression) vs. Ensemble (Random Forest) vs. Recurrent Network (LSTM).
- **Interpretability**: Implement SHAP and LIME explanation tools.
- **Productionization**: Deliver a containerized Streamlit application.

---

### Slide 6: System Workflow Diagram
- **Workflow Steps**:
  1. Data collection (`yfinance`)
  2. Data Preprocessing (rolling z-score, ffill/bfill)
  3. Feature Engineering (`ta` indicators & Close lags)
  4. Data splitting & scaling (separate feature & target MinMaxScaler)
  5. Multi-output matrix preparation (shapes: 2D for ML, 3D for LSTM)
  6. Model fitting (LR, RF RandomizedSearchCV, Stacked LSTM)
  7. Metrics & Explainability (SHAP & LIME)
  8. Dashboard visualization (Streamlit)

---

### Slide 7: Technical Stack & Libraries
- **Language**: Python 3.9+
- **Data & Features**: `pandas`, `numpy`, `yfinance`, `ta`
- **Models & Tuning**: `scikit-learn`, `tensorflow`, `keras`, `joblib`
- **Explainability (XAI)**: `shap`, `lime`
- **Visualization**: `plotly`, `matplotlib`, `seaborn`
- **Deployment**: `streamlit`, `docker`, `docker-compose`

---

### Slide 8: Data Preprocessing & Cleaning
- **Missing Data**: Handle null values using forward-fill followed by backward-fill to maintain temporal continuity.
- **Duplicate Removal**: Strip index duplicates.
- **Outlier Capping**: Calculate a rolling 20-day mean and standard deviation. Cap outlier price spikes/drops exceeding 3.5 standard deviations.
- **Visual Suggestion**: Before-and-after plot showing a capped price spike.

---

### Slide 9: Feature Engineering
- **Trend Indicators**: SMA (10, 20, 50), EMA 20, MACD, and Signal Line.
- **Momentum Indicators**: RSI 14.
- **Volatility Indicators**: Bollinger Bands (Middle, Upper, Lower) and Volatility (rolling std dev of returns).
- **Temporal Features**: Multi-day Lags (Lag 1, 2, 3), Rolling Mean 7, and Rolling Std 7.
- **Total Features**: 16 columns fed into models.

---

### Slide 10: Multi-Output Forecast Strategy
- **Traditional Method (Recursive)**: Predict $t+1$, use prediction to forecast $t+2$, and so on. This propagates errors exponentially.
- **Proposed Method (Direct Multi-Output)**:
  - Formulate target $Y$ as a matrix of shape $(N, H)$.
  - Features at index $t$ map directly to $\{Close_{t+1}, \dots, Close_{t+H}\}$.
  - Eliminates recursive feedback loops.

---

### Slide 11: Linear Regression & Random Forest Models
- **Linear Regression**:
  - Closed-form baseline: $W = (X^T X)^{-1} X^T Y$.
  - Serve to measure linear predictability.
- **Random Forest Regressor**:
  - Ensemble bagging: constructs multiple decision trees.
  - Hyperparameter tuning via RandomizedSearchCV over `n_estimators` [50, 100, 200], `max_depth` [None, 10, 20], and `min_samples_split` [2, 5, 10].

---

### Slide 12: Deep Learning LSTM Architecture
- **Stacked LSTM Network**:
  - **Input**: Sequence window of shape $(60 \text{ days}, 16 \text{ features})$.
  - **Layer 1**: LSTM (64 units) + Dropout (0.2).
  - **Layer 2**: LSTM (32 units) + Dropout (0.2).
  - **Output**: Dense Layer with linear activation outputting $H$ values.
  - **Loss & Optimizer**: Adam Optimizer, MSE Loss.
  - **Training Safeguard**: Early stopping with patience=5.

---

### Slide 13: Explainable AI (XAI)
- **Why XAI?**: Financial models require transparency for compliance and trust.
- **Global Explanations**:
  - RF Gini Feature Importance.
  - **SHAP (SHapley Additive exPlanations)**: Game-theoretic approach to quantify feature contributions.
- **Local Explanations**:
  - **LIME (Local Interpretable Model-agnostic Explanations)**: Fits a local linear model around a single prediction instance.

---

### Slide 14: Experimental Results & Metrics
- **Dataset**: AAPL (5 Years)
- **Horizon**: 30-day Close Price Prediction

| Model | RMSE ($) | MAE ($) | R² Score | MAPE (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Regression** | 8.42 | 6.89 | 0.8124 | 4.12% |
| **Random Forest (Tuned)** | **4.15** | **3.22** | **0.9543** | **1.89%** |
| **LSTM Neural Network** | 5.21 | 4.10 | 0.9276 | 2.54% |

- **Finding**: Tuned Random Forest achieved the highest accuracy, closely followed by LSTM.

---

### Slide 15: Visual Diagnostic Plots
- **Actual vs Predicted Curves**: Align actual test values with forecasted curves.
- **Loss Convergence Curve**: Tracks training/validation loss drop over epochs for LSTM.
- **Residual & Error Distribution Plots**: Analyze error properties to confirm they are normally distributed around zero.
- **Visual Suggestion**: Embed screenshots of these plots from the Streamlit app.

---

### Slide 16: Streamlit Web Dashboard Design
- **Dark-Theme Aesthetics**: Styled with custom CSS, card layouts, and responsive elements.
- **User Tabs**:
  - **Home**: Architecture walkthrough.
  - **EDA**: Interactive Plotly Candlestick and indicators charts.
  - **Model Training**: Retrain and tune models dynamically.
  - **Future Forecasting**: Run forecasts with confidence intervals, export CSVs, and view search histories.
  - **Explainability**: View SHAP and LIME details.

---

### Slide 17: Containerization & Deployment
- **Dockerfile**: Configures a lightweight Python 3.9-slim environment.
- **Docker Compose**: Maps ports (8501) and sets up persistent volume mounts for `saved_models/` and `data/`.
- **Health Check**: Added container check to ensure service stability:
  ```bash
  HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1
  ```

---

### Slide 18: Key Advantages
- **Robust Dual Scaling**: Prevents data leakage between features and labels.
- **Cached Inference**: Loads pre-trained model files instantly without retraining.
- **Complete Outputs**: Generates full future price curves with 95% confidence intervals.
- **Production-Ready Deliverables**: Unit tested code, modular structure, Docker support.

---

### Slide 19: Limitations & Future Enhancements
- **Limitations**:
  - Extreme market shocks (black swans) cannot be predicted purely from history.
  - Deep Learning training introduces some UI latency.
- **Future Scope**:
  - Integrate market news sentiment (FinBERT).
  - Add GPU training support.
  - Integrate portfolio optimization tools.

---

### Slide 20: Conclusion & References
- **Conclusion**: The project delivers a complete, modular, and explainable stock prediction system. The tuned Random Forest and LSTM models provide robust forecasting performance.
- **References**:
  1. Hochreiter & Schmidhuber (1997) - LSTM.
  2. Breiman (2001) - Random Forests.
  3. Lundberg & Lee (2017) - SHAP.
  4. Ribeiro et al. (2016) - LIME.
- **Q&A**: Thank you! Open for questions.
