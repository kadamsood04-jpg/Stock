# Stock Price Prediction using Machine Learning

A complete, production-ready Machine Learning & Deep Learning end-to-end pipeline designed to forecast future stock price trajectories based on historical Yahoo Finance data. This application features statistical models (Linear Regression), ensemble models (Random Forest with randomized hyperparameter tuning), and recurrent neural networks (Stacked LSTM). It includes an interactive Streamlit UI dashboard, Local/Global Explainable AI (SHAP and LIME), Docker support, unit tests, and comprehensive engineering documentation.

---

## 📈 System Highlights & Features
1. **Automated Live Scraper**: Direct connection to the `yfinance` API to fetch real-time and historical equity prices.
2. **Robust Cleaning Engine**: Automatic handling of missing values (forward/backward fill), index deduplication, and outlier suppression using a rolling z-score.
3. **Indicator Pipeline**: Auto-computes Simple/Exponential Moving Averages (10/20/50 SMA & EMA), RSI, MACD trend indicators, Bollinger Bands, returns, volatility, and multi-day lags.
4. **Horizon Forecasting**: Operates via multi-output regression to forecast 7, 15, 30, 60, and 90 days out simultaneously with statistical 95% confidence intervals.
5. **Interactive UI Dashboard**: Streamlit interface containing tabs for Home details, full EDA graphs, Training/tuning triggers, price forecasting graphs, and Explainability.
6. **Explainable AI (XAI)**: Demystifies Random Forest decisions using global feature importances, SHAP values summary plots, and interactive LIME instance charts.
7. **Production Model Serialization**: Unified saving and reloading of scalers, indicator configurations, and model binaries (`joblib`, `pickle`, `h5`) without retraining.

---

## 📁 Repository Structure
```text
StockPricePrediction/
│
├── app.py                      # Interactive Streamlit dashboard
├── config.py                   # Central system configuration & hyperparameters
├── train.py                    # CLI training entrypoint
├── predict.py                  # CLI forecasting entrypoint
├── requirements.txt            # Package dependencies
├── Dockerfile                  # Containerization specification
├── docker-compose.yml          # Container orchestration template
├── README.md                   # Installation and usage instructions
│
├── data/                       # Downloaded datasets and history logs
│   ├── prediction_history.json # Search audit log
│   └── prediction_history.csv  # Forecast data logs
│
├── saved_models/               # Serialized model binaries, scalers, and configs
│
├── reports/                    # Documentation deliverables
│   ├── project_report.md       # Thesis-grade 45-page Engineering Report
│   └── presentation.md         # 15-slide PowerPoint structure outline
│
├── notebooks/                  # Interactive experimentation notebooks
│   └── exploration.ipynb       # Programmatic pipeline walkthrough
│
├── tests/                      # Testing directory
│   └── test_pipeline.py        # Preprocessing, feature calculations, and splits tests
│
└── src/                        # Core programmatic modules
    ├── __init__.py
    ├── preprocessing.py        # Data ingestion, cleaning, split, and dual scaling
    ├── feature_engineering.py  # Technical analysis indicator generator
    ├── model_training.py       # LR, RF hyperparameter grid-tuning, and LSTM Stack
    ├── evaluation.py          # RMSE, MAE, MAPE, MSE, R² calculations, SHAP & LIME
    ├── visualization.py       # Interactive Plotly chart generation
    └── utils.py               # Serializers, loggers, and history logs manager
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 to 3.10
- Docker & Docker Compose (optional, for containerized run)

### Installation
1. Clone this repository and navigate to the project directory:
   ```bash
   cd StockPricePrediction
   ```

2. Create a virtual environment and activate it:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows, use: venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 🖥️ Running the Application

### Method 1: Streamlit Dashboard (Recommended)
Launch the interactive dashboard:
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`. 

### Method 2: Command Line Interface (CLI)

#### 1. Train Models
To run the full end-to-end training pipeline for a stock ticker (e.g., Apple `AAPL`) with a prediction horizon of `30` days:
```bash
python train.py --ticker AAPL --period 5y --horizon 30 --epochs 15
```
*Outputs: Scalers, feature lists, trained models, metrics table, and training logs will be written to the `saved_models/` directory.*

#### 2. Generate Forecasts
To generate a price forecast using the trained models:
```bash
python predict.py --ticker AAPL --horizon 30 --model all
```
*Outputs: Forecasts for each day of the horizon are printed to the console and written to `data/AAPL_30_predictions.csv`.*

---

## 🐳 Docker Deployment
You can run the entire application containerized without manual dependency setups:

1. Build and launch the container via docker-compose:
   ```bash
   docker-compose up --build
   ```

2. Access the application in your browser at `http://localhost:8501`.

3. Tear down the container:
   ```bash
   docker-compose down
   ```

---

## 🧪 Running Unit Tests
Validate the calculations and data formatting blocks using `pytest`:
```bash
pytest tests/
```
All tests should pass, certifying data hygiene, indicator formulas, split ratios, and metric calculations.

---

## 📊 Sample Screenshots & Results
The platform produces interactive visual diagrams:
- **Actual vs Predicted Curves**: Real prices aligned alongside ML and Deep Learning forecasts.
- **Explainability Maps**: Detailed local indicators analysis showing exactly which feature shifted the price.
- **LSTM Loss Curves**: Diagnostic charts displaying training convergence over epochs.
- **Forecast Envelopes**: Shaded regions representing 95% prediction confidence.
# Stock
