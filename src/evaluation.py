import time
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
try:
    import shap
except ImportError:
    shap = None

try:
    import lime
    import lime.lime_tabular
except ImportError:
    lime = None

from src.utils import get_logger

logger = get_logger("evaluation")

def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes Mean Absolute Percentage Error."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Avoid division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Computes all standard regression metrics.
    
    Metrics:
    - RMSE
    - MAE
    - MAPE
    - MSE
    - R2 Score
    - Explained Variance
    
    Args:
        y_true (np.ndarray): True target values.
        y_pred (np.ndarray): Predicted values.
        
    Returns:
        dict: Dictionary of metrics.
    """
    # Flatten if multi-output to get overall metrics
    y_t_flat = y_true.flatten()
    y_p_flat = y_pred.flatten()
    
    mse = mean_squared_error(y_t_flat, y_p_flat)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_t_flat, y_p_flat)
    mape = compute_mape(y_t_flat, y_p_flat)
    r2 = r2_score(y_t_flat, y_p_flat)
    explained_var = explained_variance_score(y_t_flat, y_p_flat)
    
    metrics = {
        "MSE": float(mse),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "MAPE": float(mape),
        "R2": float(r2),
        "Explained_Variance": float(explained_var)
    }
    return metrics

def compare_models(results: dict) -> pd.DataFrame:
    """
    Creates a comparison table of models based on metrics and highlights the best one.
    
    Args:
        results (dict): Dictionary where keys are model names and values are metric dicts + times.
        
    Returns:
        pd.DataFrame: Comparison dataframe.
    """
    rows = []
    for model_name, data in results.items():
        metrics = data.get("metrics", {})
        row = {
            "Model": model_name,
            "RMSE": metrics.get("RMSE", np.nan),
            "MAE": metrics.get("MAE", np.nan),
            "MSE": metrics.get("MSE", np.nan),
            "R2 Score": metrics.get("R2", np.nan),
            "MAPE (%)": metrics.get("MAPE", np.nan),
            "Explained Var": metrics.get("Explained_Variance", np.nan),
            "Training Time (s)": data.get("train_time", 0.0),
            "Prediction Time (s)": data.get("predict_time", 0.0)
        }
        rows.append(row)
        
    df_compare = pd.DataFrame(rows)
    return df_compare

def get_rf_feature_importance(rf_model, feature_cols: list) -> pd.DataFrame:
    """
    Extracts feature importance from Random Forest Regressor.
    
    Args:
        rf_model: Trained RandomForestRegressor.
        feature_cols (list): List of feature names.
        
    Returns:
        pd.DataFrame: Sorted feature importances.
    """
    logger.info("Extracting Random Forest feature importances...")
    importances = rf_model.feature_importances_
    df_imp = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)
    return df_imp

def explain_with_shap(rf_model, X_train: np.ndarray, X_test: np.ndarray, feature_cols: list, sample_size: int = 50) -> tuple:
    """
    Generates SHAP values for Random Forest model.
    We compute SHAP values for a subset of data to optimize speed.
    
    Args:
        rf_model: Trained RandomForestRegressor.
        X_train (np.ndarray): Training features.
        X_test (np.ndarray): Test features.
        feature_cols (list): Feature names.
        sample_size (int): Max test samples to explain.
        
    Returns:
        tuple: (shap_values, explainer, X_sample)
    """
    if shap is None:
        logger.warning("SHAP library is not installed. Skipping SHAP explanation.")
        return None, None, None
    logger.info("Computing SHAP values for Random Forest...")
    try:
        # Sample training data for background dataset if needed (TreeExplainer does not strict require it, but fast path)
        explainer = shap.TreeExplainer(rf_model)
        
        # Take a subset of X_test for explanation speed
        sample_idx = min(len(X_test), sample_size)
        X_sample = X_test[-sample_idx:]
        
        shap_values = explainer.shap_values(X_sample)
        
        # If multi-output, shap_values is a list of arrays (one for each horizon day)
        # We'll return the values for the 1st day (horizon index 0) or complete list
        return shap_values, explainer, X_sample
    except Exception as e:
        logger.error(f"Error computing SHAP values: {str(e)}")
        return None, None, None

def explain_with_lime(rf_model, X_train: np.ndarray, X_test: np.ndarray, feature_cols: list, instance_idx: int = -1) -> tuple:
    """
    Generates LIME explanation for a single prediction instance.
    
    Args:
        rf_model: Trained RandomForestRegressor.
        X_train (np.ndarray): Training features.
        X_test (np.ndarray): Test features.
        feature_cols (list): Feature names.
        instance_idx (int): Index of test instance to explain.
        
    Returns:
        tuple: (lime_explanation, lime_explainer)
    """
    if lime is None:
        logger.warning("LIME library is not installed. Skipping LIME explanation.")
        return None, None
    logger.info("Generating LIME explanation...")
    try:
        # Create LIME Tabular Explainer
        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train,
            feature_names=feature_cols,
            class_names=["Close_t+1"],
            mode="regression",
            random_state=42
        )
        
        # Since it's multi-output, LIME needs a single-output prediction function.
        # We explain the first step prediction (index 0).
        predict_fn = lambda x: rf_model.predict(x)[:, 0] if len(rf_model.predict(x).shape) > 1 else rf_model.predict(x)
        
        # Select instance to explain (by default, the latest one)
        instance = X_test[instance_idx]
        
        exp = explainer.explain_instance(
            data_row=instance,
            predict_fn=predict_fn,
            num_features=10
        )
        
        return exp, explainer
    except Exception as e:
        logger.error(f"Error generating LIME explanation: {str(e)}")
        return None, None
