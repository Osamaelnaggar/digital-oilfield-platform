
# ==========================================================
# PURPOSE
# ==========================================================
#
# This module trains an XGBoost production forecasting model
# for oilfield data.
#
# It is designed to:
# - Capture nonlinear reservoir behavior
# - Handle feature interactions
# - Improve forecasting stability
# - Predict oil production (oil_bpd)
#
# INPUT
#   data/processed/ml_features.parquet
#
# OUTPUTS
#   data/models/xgboost_model.pkl
#   data/predictions/xgb_predictions.csv
#
# ==========================================================
# FILE: ml/xgboost_model.py
# ==========================================================

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import pickle

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "ml_features.parquet"

MODEL_DIR = PROJECT_ROOT / "data" / "models"
PRED_DIR = PROJECT_ROOT / "data" / "predictions"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "xgboost_model.pkl"
PRED_FILE = PRED_DIR / "xgb_predictions.csv"


# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("XGBOOST_MODEL")


# ==========================================================
# LOAD DATA
# ==========================================================

def load_data():

    logger.info("Checking input file...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing file: {INPUT_FILE}"
        )

    logger.info(f"Reading dataset: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)

    logger.info(f"Loaded dataset: {df.shape}")

    logger.info(
        f"Dataset columns ({len(df.columns)}): "
        f"{list(df.columns)}"
    )

    return df


# ==========================================================
# FEATURE SETUP
# ==========================================================

def prepare_dataset(df: pd.DataFrame):

    logger.info("====================================")
    logger.info("PREPARING DATASET")
    logger.info("====================================")

    target = "oil_bpd"

    features = [
        "gas_mscfd",
        "water_bpd",
        "flow_time",
        "choke_size",
        "tubing_pressure",
        "casing_pressure",
        "water_cut",
        "gor",
        "oil_lag_1",
        "oil_lag_7",
        "oil_roll_mean_7",
        "oil_roll_std_7",
        "production_index",
        "volatility",
        "stability_score",
        "weekday",
        "month"
    ]

    # ------------------------------------------------------
    # Validate target
    # ------------------------------------------------------

    if target not in df.columns:
        raise KeyError(
            f"Target column '{target}' not found in dataset. "
            f"Available columns: {list(df.columns)}"
        )

    # ------------------------------------------------------
    # Validate features
    # ------------------------------------------------------

    missing_features = [
        feature
        for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        raise KeyError(
            f"Missing feature columns: {missing_features}"
        )

    logger.info(f"Target column: {target}")
    logger.info(f"Number of features: {len(features)}")

    # ------------------------------------------------------
    # Check missing values
    # ------------------------------------------------------

    logger.info("Checking missing values...")

    missing_before = df[features + [target]].isna().sum().sum()

    logger.info(
        f"Total missing values before dropna: {missing_before}"
    )

    # ------------------------------------------------------
    # Remove missing rows
    # ------------------------------------------------------

    original_rows = len(df)

    df = df.dropna(
        subset=features + [target]
    ).copy()

    removed_rows = original_rows - len(df)

    logger.info(
        f"Rows before dropna: {original_rows}"
    )

    logger.info(
        f"Rows removed: {removed_rows}"
    )

    logger.info(
        f"Rows after dropna: {len(df)}"
    )

    # ------------------------------------------------------
    # Create X and y
    # ------------------------------------------------------

    logger.info("Creating feature matrix X...")

    X = df[features]

    logger.info("Creating target vector y...")

    y = df[target]

    logger.info(
        f"Prepared X shape: {X.shape}"
    )

    logger.info(
        f"Prepared y shape: {y.shape}"
    )

    logger.info(
        f"Feature columns: {list(X.columns)}"
    )

    # ------------------------------------------------------
    # Validate numeric data
    # ------------------------------------------------------

    non_numeric = X.select_dtypes(
        exclude=[np.number]
    ).columns.tolist()

    if non_numeric:
        raise TypeError(
            f"Non-numeric feature columns found: {non_numeric}"
        )

    if not pd.api.types.is_numeric_dtype(y):
        raise TypeError(
            f"Target column '{target}' is not numeric. "
            f"Detected dtype: {y.dtype}"
        )

    logger.info("Feature and target validation completed.")

    return X, y, df


# ==========================================================
# TRAIN MODEL
# ==========================================================

def train_model(X_train, y_train):

    logger.info("====================================")
    logger.info("CREATING XGBOOST MODEL")
    logger.info("====================================")

    logger.info(
        f"Training samples: {len(X_train)}"
    )

    logger.info(
        f"Training features: {X_train.shape[1]}"
    )

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="reg:squarederror",
        n_jobs=2
    )

    logger.info("XGBoost model created.")

    logger.info("Starting model.fit()...")

    model.fit(
        X_train,
        y_train
    )

    logger.info("model.fit() completed successfully.")

    return model


# ==========================================================
# EVALUATION
# ==========================================================

def evaluate(model, X_test, y_test):

    logger.info("====================================")
    logger.info("MODEL EVALUATION")
    logger.info("====================================")

    logger.info(
        f"Evaluation samples: {len(X_test)}"
    )

    logger.info("Generating predictions...")

    preds = model.predict(X_test)

    logger.info("Predictions generated successfully.")

    mae = mean_absolute_error(
        y_test,
        preds
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            preds
        )
    )

    logger.info(f"MAE  : {mae:.4f}")
    logger.info(f"RMSE : {rmse:.4f}")

    return preds, mae, rmse


# ==========================================================
# SAVE MODEL
# ==========================================================

def save_model(model):

    logger.info("====================================")
    logger.info("SAVING XGBOOST MODEL")
    logger.info("====================================")

    logger.info(
        f"Model path: {MODEL_FILE}"
    )

    with open(
        MODEL_FILE,
        "wb"
    ) as f:

        pickle.dump(
            model,
            f
        )

    logger.info("Model saved successfully.")


# ==========================================================
# SAVE PREDICTIONS
# ==========================================================

def save_predictions(df_test, preds):

    logger.info("====================================")
    logger.info("SAVING PREDICTIONS")
    logger.info("====================================")

    output = df_test.copy()

    output["predicted_oil_bpd"] = preds

    logger.info(
        f"Prediction output shape: {output.shape}"
    )

    logger.info(
        f"Prediction file: {PRED_FILE}"
    )

    output.to_csv(
        PRED_FILE,
        index=False
    )

    logger.info("Predictions saved successfully.")


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def train_xgboost_model():

    logger.info("====================================")
    logger.info("XGBOOST TRAINING STARTED")
    logger.info("====================================")

    # ------------------------------------------------------
    # STEP 1: LOAD DATA
    # ------------------------------------------------------

    logger.info("STEP 1/6: Loading dataset...")

    df = load_data()

    logger.info(
        f"Raw dataset shape: {df.shape}"
    )

    # ------------------------------------------------------
    # STEP 2: PREPARE DATA
    # ------------------------------------------------------

    logger.info("STEP 2/6: Preparing dataset...")

    X, y, df = prepare_dataset(df)

    logger.info(
        f"Prepared X shape: {X.shape}"
    )

    logger.info(
        f"Prepared y shape: {y.shape}"
    )

    # ------------------------------------------------------
    # STEP 3: TRAIN / TEST SPLIT
    # ------------------------------------------------------

    logger.info(
        "STEP 3/6: Splitting dataset..."
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    logger.info(
        f"X_train shape: {X_train.shape}"
    )

    logger.info(
        f"X_test shape: {X_test.shape}"
    )

    logger.info(
        f"y_train shape: {y_train.shape}"
    )

    logger.info(
        f"y_test shape: {y_test.shape}"
    )

    # ------------------------------------------------------
    # STEP 4: TRAIN MODEL
    # ------------------------------------------------------

    logger.info(
        "STEP 4/6: Training XGBoost model..."
    )

    model = train_model(
        X_train,
        y_train
    )

    logger.info(
        "XGBoost training completed."
    )

    # ------------------------------------------------------
    # STEP 5: EVALUATE MODEL
    # ------------------------------------------------------

    logger.info(
        "STEP 5/6: Evaluating model..."
    )

    preds, mae, rmse = evaluate(
        model,
        X_test,
        y_test
    )

    logger.info(
        "Model evaluation completed."
    )

    # ------------------------------------------------------
    # STEP 6: SAVE OUTPUTS
    # ------------------------------------------------------

    logger.info(
        "STEP 6/6: Saving model and predictions..."
    )

    save_model(
        model
    )

    save_predictions(
        X_test.assign(
            oil_bpd=y_test
        ),
        preds
    )

    # ------------------------------------------------------
    # COMPLETE
    # ------------------------------------------------------

    logger.info("====================================")
    logger.info("XGBOOST COMPLETED SUCCESSFULLY")
    logger.info("====================================")

    logger.info(
        f"MAE         : {mae:.4f}"
    )

    logger.info(
        f"RMSE        : {rmse:.4f}"
    )

    logger.info(
        f"Model saved : {MODEL_FILE}"
    )

    logger.info(
        f"Pred saved  : {PRED_FILE}"
    )

    logger.info("====================================")

    return {
        "mae": mae,
        "rmse": rmse
    }


# ==========================================================
# SIX-MODEL COMPARISON: per-well backtest + future forecast +
# learning curve — added for the Model Comparison tab. Does not change
# train_xgboost_model()'s existing behavior/output files above; this is
# purely additive.
# ==========================================================

from ml.model_utils import (
    TREE_FEATURE_COLS, run_tree_model_pipeline, compute_and_save_learning_curve,
)


def build_xgb_model():
    return XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        objective="reg:squarederror", n_jobs=2,
    )


def run_forecast_pipeline(wells=None):
    """Per real well: backtest against the last 60 real days, then a 90-day
    future forecast beyond the real data. See ml/model_utils.py."""
    logger.info("XGBoost — per-well backtest + future forecast")
    return run_tree_model_pipeline("XGBoost", build_xgb_model,
                                    feature_cols=TREE_FEATURE_COLS, wells=wells)


def run_learning_curve():
    df = load_data()
    X, y, _ = prepare_dataset(df)
    return compute_and_save_learning_curve("XGBoost", build_xgb_model, X, y)


# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    train_xgboost_model()
    run_forecast_pipeline()
    run_learning_curve()

    # # This module trains an XGBoost production forecasting model for oilfield data.

    # # It is designed to outperform baseline models by:

    # # Capturing nonlinear reservoir behavior
    # # Handling feature interactions better than Random Forest
    # # Improving forecasting stability for production decline patterns
    # # INPUT
    # # data/processed/ml_features.parquet
    # # OUTPUTS
    # # data/models/xgboost_model.pkl
    # # data/predictions/xgb_predictions.csv

    # # ==========================================================
    # # FILE: ml/xgboost_model.py
    # # ==========================================================

    # import pandas as pd
    # import numpy as np
    # from pathlib import Path
    # import logging
    # import pickle

    # from xgboost import XGBRegressor
    # from sklearn.model_selection import train_test_split
    # from sklearn.metrics import mean_absolute_error, mean_squared_error

    # # ==========================================================
    # # CONFIGURATION
    # # ==========================================================

    # PROJECT_ROOT = Path(__file__).resolve().parent.parent

    # INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "ml_features.parquet"

    # MODEL_DIR = PROJECT_ROOT / "data" / "models"
    # PRED_DIR = PROJECT_ROOT / "data" / "predictions"

    # MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # PRED_DIR.mkdir(parents=True, exist_ok=True)

    # MODEL_FILE = MODEL_DIR / "xgboost_model.pkl"
    # PRED_FILE = PRED_DIR / "xgb_predictions.csv"

    # # ==========================================================
    # # LOGGING
    # # ==========================================================

    # logging.basicConfig(
    #     level=logging.INFO,
    #     format="%(asctime)s | %(levelname)s | %(message)s"
    # )

    # logger = logging.getLogger("XGBOOST_MODEL")

    # # ==========================================================
    # # LOAD DATA
    # # ==========================================================

    # def load_data():

    #     if not INPUT_FILE.exists():
    #         raise FileNotFoundError(f"Missing file: {INPUT_FILE}")

    #     df = pd.read_parquet(INPUT_FILE)

    #     logger.info(f"Loaded dataset: {df.shape}")

    #     return df

    # # ==========================================================
    # # FEATURE SETUP
    # # ==========================================================

    # def prepare_dataset(df: pd.DataFrame):

    #     target = "oil_bpd"

    #     features = [
    #         "gas_mscfd",
    #         "water_bpd",
    #         "flow_time",
    #         "choke_size",
    #         "tubing_pressure",
    #         "casing_pressure",
    #         "water_cut",
    #         "gor",
    #         "oil_lag_1",
    #         "oil_lag_7",
    #         "oil_roll_mean_7",
    #         "oil_roll_std_7",
    #         "production_index",
    #         "volatility",
    #         "stability_score",
    #         "weekday",
    #         "month"
    #     ]

    #     df = df.dropna()

    #     X = df[features]
    #     y = df[target]

    #     return X, y, df

    # # ==========================================================
    # # TRAIN MODEL
    # # ==========================================================

    # def train_model(X_train, y_train):

    #     model = XGBRegressor(
    #         n_estimators=300,
    #         learning_rate=0.05,
    #         max_depth=8,
    #         subsample=0.8,
    #         colsample_bytree=0.8,
    #         random_state=42,
    #         objective="reg:squarederror"
    #     )

    #     model.fit(X_train, y_train)

    #     return model

    # # ==========================================================
    # # EVALUATION
    # # ==========================================================

    # def evaluate(model, X_test, y_test):

    #     preds = model.predict(X_test)

    #     mae = mean_absolute_error(y_test, preds)
    #     rmse = np.sqrt(mean_squared_error(y_test, preds))

    #     logger.info(f"MAE  : {mae:.4f}")
    #     logger.info(f"RMSE : {rmse:.4f}")

    #     return preds, mae, rmse

    # # ==========================================================
    # # SAVE MODEL
    # # ==========================================================

    # def save_model(model):

    #     with open(MODEL_FILE, "wb") as f:
    #         pickle.dump(model, f)

    # # ==========================================================
    # # SAVE PREDICTIONS
    # # ==========================================================

    # def save_predictions(df_test, preds):

    #     output = df_test.copy()
    #     output["predicted_oil_bpd"] = preds

    #     output.to_csv(PRED_FILE, index=False)

    # # ==========================================================
    # # MAIN PIPELINE
    # # ==========================================================

    # def train_xgboost_model():

    #     logger.info("====================================")
    #     logger.info("XGBOOST TRAINING STARTED")
    #     logger.info("====================================")

    #     df = load_data()

    #     X, y, df = prepare_dataset(df)

    #     X_train, X_test, y_train, y_test = train_test_split(
    #         X, y, test_size=0.2, random_state=42
    #     )

    #     model = train_model(X_train, y_train)

    #     preds, mae, rmse = evaluate(model, X_test, y_test)

    #     save_model(model)
    #     save_predictions(X_test.assign(oil_bpd=y_test), preds)

    #     logger.info("====================================")
    #     logger.info("XGBOOST COMPLETED")
    #     logger.info(f"Model saved : {MODEL_FILE}")
    #     logger.info(f"Pred saved  : {PRED_FILE}")
    #     logger.info("====================================")

    #     return {
    #         "mae": mae,
    #         "rmse": rmse
    #     }

    # # ==========================================================
    # # EXECUTION
    # # ==========================================================

    # if __name__ == "__main__":

    #     train_xgboost_model()