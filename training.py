# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# 2. LOAD DATASET
df = pd.read_csv("air_quality_dataset.csv")
print("First five records:")
print(df.head())
print("\nDataset Information:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())

# 3. DATA PREPROCESSING & MISSING VALUE HANDLING
# Remove duplicate records
df = df.drop_duplicates()

# Drop rows where the target variable (Temperature) is missing
df = df.dropna(subset=["Temperature"])

# Separate input features and target variable
X = df.drop("Temperature", axis=1)
y = df["Temperature"]

# 4. SPLIT DATASET
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)
print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 5. DEFINE MODELS (WITH MISSING-VALUE IMPUTATION INSIDE PIPELINES)
# Fitting SimpleImputer inside each Pipeline prevents data leakage from X_test.
baseline_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", DummyRegressor(strategy="mean")),
])

linear_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", LinearRegression()),
])

rf_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
])

models = {
    "Baseline (DummyRegressor)": baseline_model,
    "Linear Regression": linear_model,
    "Random Forest Regressor": rf_model,
}

# 6. TRAIN, PREDICT, AND EVALUATE EACH MODEL
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": round(mae, 3),
        "MSE": round(mse, 3),
        "RMSE": round(rmse, 3),
        "R2 Score": round(r2, 3),
    })

    print(f"\n--- {name.upper()} EVALUATION ---")
    print("Actual Values (first 5)   :", y_test.head().values)
    print("Predicted Values (first 5):", np.round(y_pred[:5], 3))
    print("MAE     :", round(mae, 3))
    print("MSE     :", round(mse, 3))
    print("RMSE    :", round(rmse, 3))
    print("R2 Score:", round(r2, 3))

# 7. SUMMARY COMPARISON TABLE
results_df = pd.DataFrame(results)
print("\n--- MODEL COMPARISON SUMMARY ---")
print(results_df.to_string(index=False))

# 8. PREDICT A NEW SAMPLE
new_data = pd.DataFrame([{
    "PM2.5": 50,
    "PM10": 80,
    "NOx": 90,
    "NO2": 40,
    "SO2": 12,
    "VOCs": 110,
    "CO": 2.1,
    "CO2": 440,
    "CH4": 2.2,
}])

print("\n--- PREDICTED TEMPERATURE FOR NEW SAMPLE ---")
for name, model in models.items():
    prediction = model.predict(new_data)[0]
    print(f"{name}: {round(prediction, 2)} °C")