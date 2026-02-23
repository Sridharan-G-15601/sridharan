# Trip Cost Prediction

Simple Streamlit app to predict trip costs using a trained Random Forest model.

Prerequisites
- Python 3.8+
- `trip_cost_model.pkl` and `model_columns.pkl` present in the project root (created by training script)

Install
```
pip install -r requirements.txt
```

Run the Streamlit app
```
streamlit run st_trip.py
```

If you don't have the model files, train and save them using the training script:
```
python ML_model_accuracy.py
```
This script uses `joblib.dump()` to write `trip_cost_model.pkl` and `model_columns.pkl`.

Notes
- The Streamlit app loads `model_columns.pkl` to dynamically build input fields and one-hot columns. Select categorical values exactly as listed in the dropdowns to match training categories.
- If you want a quick Windows launch, use `start_streamlit.bat`.
