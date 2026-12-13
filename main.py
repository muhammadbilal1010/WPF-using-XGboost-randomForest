"""
WPF Using Random Forest and XGBoost

Wind Power Forecasting: predict turbine ActivePower from sensor and
weather measurements using Random Forest and XGBoost regressors.

Dataset: Kaggle "theforcecoder/wind-power-forecasting" (Turbine_Data.csv)
Place Turbine_Data.csv in this folder, or download it with kagglehub.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

DATA_FILE = "Turbine_Data.csv"
TARGET = "ActivePower"

FULL_FEATURES = [
    "BearingShaftTemperature",
    "GearboxBearingTemperature",
    "GearboxOilTemperature",
    "GeneratorRPM",
    "GeneratorWinding1Temperature",
    "GeneratorWinding2Temperature",
    "RotorRPM",
    "WindSpeed",
]

REDUCED_FEATURES = ["WindSpeed", "GeneratorRPM", "RotorRPM"]
SINGLE_FEATURE = ["WindSpeed"]


def load_data(path=DATA_FILE):
    """Load turbine data and apply the cleaning steps from the notebook."""
    data = pd.read_csv(path, parse_dates=["Unnamed: 0"], index_col=0)
    print(f"Initial shape: {data.shape}")

    data = data.drop_duplicates()
    print(f"After dropping duplicates: {data.shape}")

    # Drop constant columns
    for col in ["WTG", "ControlBoxTemperature"]:
        if col in data.columns and data[col].nunique() <= 1:
            data = data.drop(columns=[col])

    # Remove rows with negative active power
    data = data[data[TARGET] >= 0]
    print(f"After removing negative {TARGET}: {len(data)} rows")
    return data


def chronological_split(data, features, train_ratio=0.8):
    """Select features, drop missing values, split by time order (no shuffle)."""
    model_data = data[features + [TARGET]].dropna()
    print(f"Cleaned data size (after dropping NaNs): {len(model_data)}")

    split_idx = int(len(model_data) * train_ratio)
    train = model_data.iloc[:split_idx]
    test = model_data.iloc[split_idx:]
    print(f"Training on: {len(train)} samples")
    print(f"Testing on: {len(test)} samples")
    return train[features], train[TARGET], test[features], test[TARGET]


def evaluate(name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{name}: R2={r2:.6f}, MAE={mae:.6f}, RMSE={rmse:.6f}")
    return {"Model": name, "R2": r2, "MAE": mae, "RMSE": rmse}


def main():
    data = load_data()

    # Correlation of each feature with the target
    correlations = data.corr(numeric_only=True)[TARGET].sort_values(ascending=False)
    print("\nCorrelation with ActivePower:")
    print(correlations)

    x_train, y_train, x_test, y_test = chronological_split(data, FULL_FEATURES)

    results = []

    print("\nTraining Random Forest...")
    random_forest = RandomForestRegressor(
        n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
    )
    random_forest.fit(x_train, y_train)
    results.append(evaluate("Random Forest", y_test, random_forest.predict(x_test)))

    print("Training XGBoost (full features)...")
    xgboost = XGBRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42
    )
    xgboost.fit(x_train, y_train)
    results.append(evaluate("XGBoost", y_test, xgboost.predict(x_test)))

    # XGBoost feature-set comparison
    for label, features in [
        ("XGBoost Reduced (Kinetics Only)", REDUCED_FEATURES),
        ("XGBoost Single Feature (WindSpeed)", SINGLE_FEATURE),
    ]:
        print(f"Training {label}...")
        x_tr, y_tr, x_te, y_te = chronological_split(data, features)
        model = XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42
        )
        model.fit(x_tr, y_tr)
        results.append(evaluate(label, y_te, model.predict(x_te)))

    print("\n========== MODEL COMPARISON ==========")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
