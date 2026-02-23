import pickle
import numpy as np
import pandas as pd
from pickle import UnpicklingError

def load_model(path):
    # try regular pickle
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except UnpicklingError:
        pass
    except Exception:
        # continue to other fallbacks
        pass

    # try pickle with latin1 (useful for Py2->Py3 pickles)
    try:
        with open(path, "rb") as f:
            return pickle.load(f, encoding="latin1")
    except Exception:
        pass

    # try joblib (common for sklearn models)
    try:
        from joblib import load as joblib_load
        return joblib_load(path)
    except Exception as e:
        raise RuntimeError(
            "Failed to load model. If the model was saved with joblib, install joblib "
            "(pip install joblib) and/or re-save the model using pickle protocol compatible with your Python version."
        ) from e

model = load_model("trip_cost_model.pkl")
# Try to load the column names used during training (saved by training script)
try:
    import joblib
    model_columns = joblib.load("model_columns.pkl")
except Exception:
    model_columns = None

print("✅ Trip Cost Prediction System")
print("--------------------------------")

# If we have saved model columns, prompt for the full set of inputs used by the model.
if model_columns is None:
    print("model_columns.pkl not found. The model expects a fixed feature vector.")
    print("Please ensure model_columns.pkl is present in the working directory.")
    raise SystemExit(1)

# Ask for numeric features (as present in training CSV)
distance_km = float(input("Enter Distance (km): "))
trip_days = int(input("Enter Number of Days: "))
num_people = int(input("Enter Number of People: "))
city_cost_index = float(input("Enter City Cost Index (approx): "))
travel_cost = float(input("Enter Travel Cost (total for group, approx): "))
hotel_cost = float(input("Enter Hotel Cost (total for stay, approx): "))
food_cost = float(input("Enter Food Cost (total for stay, approx): "))

# Ask for categorical features. NOTE: these must match the training values exactly.
print("Enter categorical values EXACTLY as in training data (case-sensitive).")
source_city = input("Source City (e.g. Angul District): ")
destination_city = input("Destination City (e.g. Salaya): ")
transport_mode = input("Transport Mode (e.g. Bus, Train, Car, Flight): ")
season = input("Season (e.g. Monsoon, Winter, Summer): ")
hotel_type = input("Hotel Type (e.g. Budget, Luxury): ")

# Build a single-row DataFrame and populate columns to match model_columns
row = {
    "distance_km": distance_km,
    "trip_days": trip_days,
    "num_people": num_people,
    "city_cost_index": city_cost_index,
    "travel_cost": travel_cost,
    "hotel_cost": hotel_cost,
    "food_cost": food_cost,
}

df = pd.DataFrame([row])

# Fill one-hot / dummy columns for categorical variables used during training
prefix_map = {
    "source_city": source_city,
    "destination_city": destination_city,
    "transport_mode": transport_mode,
    "season": season,
    "hotel_type": hotel_type,
}

for col in model_columns:
    if col in df.columns:
        continue
    # check for dummy columns like 'transport_mode_Bus' or 'source_city_Angul District'
    for prefix, val in prefix_map.items():
        if col.startswith(prefix + "_"):
            df[col] = 1 if col == f"{prefix}_{val}" else 0
            break
    else:
        # if column wasn't set, add it with 0
        df[col] = 0

# Reorder columns to exactly match model_columns
df = df.reindex(columns=model_columns, fill_value=0)

# Ensure numeric dtype
X_input = df.astype(float)

# Predict
prediction = model.predict(X_input)

print("--------------------------------")
print(f"💰 Estimated Trip Cost: ₹ {prediction[0]:,.2f}")

