import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# ================================
# STEP 1: LOAD DATASET
# ================================

df = pd.read_csv(r"D:\Tour_Estimator\Final_Trip_Cost_ML_Dataset.csv")

print(df.head())
print(df.info())

# ================================
# STEP 2: DEFINE FEATURES & TARGET
# ================================

X = df.drop("total_trip_cost", axis=1)
y = df["total_trip_cost"]

# ================================
# STEP 3: ENCODE CATEGORICAL COLUMNS
# ================================

categorical_cols = [
    "source_city",
    "destination_city",
    "transport_mode",
    "season",
    "hotel_type"
]

X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# ================================
# STEP 4: TRAIN-TEST SPLIT
# ================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ================================
# STEP 5: MODEL EVALUATION FUNCTION
# ================================

def evaluate(model_name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"\n📊 {model_name} Performance")
    print(f"MAE  : {mae:.2f}")
    print(f"MSE  : {mse:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.4f}")

# ================================
# STEP 6: GRID SEARCH SETUP
# ================================

rf = RandomForestRegressor(random_state=42)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", "log2"]
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,
    verbose=2
)

# ================================
# STEP 7: TRAIN WITH GRID SEARCH
# ================================

grid_search.fit(X_train, y_train)

print("\n✅ Best Parameters Found:")
print(grid_search.best_params_)

best_rf = grid_search.best_estimator_

# ================================
# STEP 8: PREDICTION & EVALUATION
# ================================

y_pred_rf = best_rf.predict(X_test)

evaluate("Random Forest Regressor (GridSearch)", y_test, y_pred_rf)

import joblib

# Save trained model
joblib.dump(best_rf, "trip_cost_model.pkl")

# Save column names (VERY IMPORTANT)
joblib.dump(X.columns.tolist(), "model_columns.pkl")

print("✅ Model and columns saved successfully")