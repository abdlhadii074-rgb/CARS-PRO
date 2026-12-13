import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Used Car Price Prediction", page_icon="🚗", layout="centered")

@st.cache_resource
def load_artifacts():
    return joblib.load("KNNmodel.pkl")

artifacts = load_artifacts()
model = artifacts["model"]
encoders = artifacts["encoders"]

st.title("🚗 Used Car Price Prediction")
st.write("Estimate a used car's price in Pakistan (PKR) using machine learning.")

def choose_value(column, label):
    classes = list(encoders[column].classes_)
    return st.selectbox(label, classes)

with st.form("car_details"):
    make = choose_value("Make", "Car Make")
    model_name = choose_value("Model", "Car Model")
    version = choose_value("Version", "Version")
    make_year = st.number_input("Manufacturing Year", min_value=1980, max_value=2026, value=2019, step=1)
    cc = st.number_input("Engine Capacity (CC)", min_value=100, max_value=10000, value=1300, step=100)
    assembly = choose_value("Assembly", "Assembly")
    mileage = st.number_input("Mileage (km)", min_value=0, max_value=1_000_000, value=60000, step=1000)
    city = choose_value("Registered City", "Registered City")
    transmission = choose_value("Transmission", "Transmission")
    submitted = st.form_submit_button("Predict Price")

if submitted:
    row = {
        "Make": make,
        "Model": model_name,
        "Version": version,
        "Make_Year": int(make_year),
        "CC": int(cc),
        "Assembly": assembly,
        "Mileage": int(mileage),
        "Registered City": city,
        "Transmission": transmission,
    }

    try:
        encoded = {}
        for col, value in row.items():
            if col in encoders:
                encoded[col] = int(encoders[col].transform([str(value)])[0])
            else:
                encoded[col] = value

        input_df = pd.DataFrame([encoded], columns=[
            "Make", "Model", "Version", "Make_Year", "CC", "Assembly",
            "Mileage", "Registered City", "Transmission"
        ])
        prediction = float(model.predict(input_df)[0])
        st.success(f"Estimated Price: PKR {prediction:,.0f}")
        st.caption("This is an estimate based on the training data, not a guaranteed market price.")
    except ValueError:
        st.error("One of the selected values was not found in the saved encoders. Please check the model file.")
