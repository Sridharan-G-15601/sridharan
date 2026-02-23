import streamlit as st
import pandas as pd
import joblib
import sys

st.set_page_config(
    page_title="Trip Cost Prediction",
    page_icon="💰",
    layout="centered"
)

import streamlit as st
import pandas as pd
import joblib
from typing import List

st.set_page_config(page_title="Trip Cost Prediction", page_icon="💰", layout="centered")


@st.cache_resource
def load_model_and_columns():
    try:
        model = joblib.load("trip_cost_model.pkl")
        columns = joblib.load("model_columns.pkl")
        return model, columns
    except Exception:
        st.error("❌ Could not load `trip_cost_model.pkl` and/or `model_columns.pkl`.")
        st.stop()


model, model_columns = load_model_and_columns()

st.title("💰 Trip Cost Prediction System")
st.markdown("Predict the estimated trip cost using a trained Random Forest model.")


def get_categories(prefix: str) -> List[str]:
    return sorted([c[len(prefix) + 1 :] for c in model_columns if c.startswith(prefix + "_")])


with st.expander("Available categorical options (from model)"):
    st.write("**Source City**", get_categories("source_city"))
    st.write("**Destination City**", get_categories("destination_city"))
    st.write("**Transport Mode**", get_categories("transport_mode"))
    st.write("**Season**", get_categories("season"))
    st.write("**Hotel Type**", get_categories("hotel_type"))

st.divider()

st.subheader("Trip Details")
distance_km = st.number_input("Distance (km)", min_value=0.0, step=10.0, format="%.2f")
trip_days = st.number_input("Trip Days", min_value=1, step=1)
num_people = st.number_input("Number of People", min_value=1, step=1)
city_cost_index = st.number_input("City Cost Index", min_value=0.0, step=0.1, format="%.2f")

travel_cost = st.number_input("Travel Cost (Total)", min_value=0.0, step=500.0, format="%.2f")
hotel_cost = st.number_input("Hotel Cost (Total)", min_value=0.0, step=500.0, format="%.2f")
food_cost = st.number_input("Food Cost (Total)", min_value=0.0, step=200.0, format="%.2f")

st.divider()

st.subheader("Categorical Information")
source_city = st.selectbox("Source City", options=get_categories("source_city"))
destination_city = st.selectbox("Destination City", options=get_categories("destination_city"))
transport_mode = st.selectbox("Transport Mode", options=get_categories("transport_mode"))
season = st.selectbox("Season", options=get_categories("season"))
hotel_type = st.selectbox("Hotel Type", options=get_categories("hotel_type"))


def build_input_row():
    row = {
        "distance_km": distance_km,
        "trip_days": int(trip_days),
        "num_people": int(num_people),
        "city_cost_index": city_cost_index,
        "travel_cost": travel_cost,
        "hotel_cost": hotel_cost,
        "food_cost": food_cost,
    }
    df = pd.DataFrame([row])

    # Ensure all model columns exist and are initialized to 0
    for col in model_columns:
        if col not in df.columns:
            df[col] = 0

    # Set one-hot columns if they exist in the trained columns
    def set_one_hot(prefix: str, value: str):
        colname = f"{prefix}_{value}"
        if colname in df.columns:
            df[colname] = 1
        else:
            st.warning(f"Category '{value}' not found for '{prefix}'. Using defaults.")

    set_one_hot("source_city", source_city)
    set_one_hot("destination_city", destination_city)
    set_one_hot("transport_mode", transport_mode)
    set_one_hot("season", season)
    set_one_hot("hotel_type", hotel_type)

    # Reorder and cast to numeric
    df = df.reindex(columns=model_columns, fill_value=0)
    df = df.astype(float)
    return df


if st.button("🔮 Predict Trip Cost"):
    input_df = build_input_row()
    prediction = model.predict(input_df)[0]
    st.success(f"💰 Estimated Trip Cost: ₹ {prediction:,.2f}")
    with st.expander("View input features sent to model"):
        st.dataframe(input_df.transpose())


