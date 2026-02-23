#STEP 1: Load Dataset & Split Features/Target

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load encoded dataset

df = pd.read_csv("Encoded_Trip_Cost_ML_Dataset.csv")

print("Dataset shape:", df.shape)

# Split features & target

X = df.drop(columns=["total_trip_cost"])
y = df["total_trip_cost"]

#📌 STEP 2: Train–Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

#📌 STEP 3: Feature Scaling (IMPORTANT for some models)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#📌 STEP 4: Define Evaluation Function

def evaluate(model_name, y_true, y_pred):
    print(f"\n🔹 {model_name}")
    print("MAE :", mean_absolute_error(y_true, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("R²  :", r2_score(y_true, y_pred))

#📌 STEP 5: Train ALL Regression Models

# 1️⃣ Linear Regression

from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)
evaluate("Linear Regression", y_test, y_pred_lr)

# 2️⃣ Ridge Regression

from sklearn.linear_model import Ridge

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)

y_pred_ridge = ridge.predict(X_test_scaled)
evaluate("Ridge Regression", y_test, y_pred_ridge)

# 3️⃣ Lasso Regression

from sklearn.linear_model import Lasso

lasso = Lasso(alpha=0.01)
lasso.fit(X_train_scaled, y_train)

y_pred_lasso = lasso.predict(X_test_scaled)
evaluate("Lasso Regression", y_test, y_pred_lasso)

# 4️⃣ ElasticNet Regression

from sklearn.linear_model import ElasticNet

elastic = ElasticNet(alpha=0.01, l1_ratio=0.5)
elastic.fit(X_train_scaled, y_train)

y_pred_elastic = elastic.predict(X_test_scaled)
evaluate("ElasticNet Regression", y_test, y_pred_elastic)

# 5️⃣ Decision Tree Regressor

from sklearn.tree import DecisionTreeRegressor

dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)
evaluate("Decision Tree Regressor", y_test, y_pred_dt)

# 6️⃣ Random Forest Regressor

from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
evaluate("Random Forest Regressor", y_test, y_pred_rf)

# 7️⃣ Gradient Boosting Regressor

from sklearn.ensemble import GradientBoostingRegressor

gbr = GradientBoostingRegressor(random_state=42)
gbr.fit(X_train, y_train)

y_pred_gbr = gbr.predict(X_test)
evaluate("Gradient Boosting Regressor", y_test, y_pred_gbr)