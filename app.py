
import traceback
import hashlib
import platform
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import streamlit as st

from pathlib import Path

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "CarPriceModel.pkl"

# Load saved model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("CarPriceModel.pkl file is missing.")
    st.stop()

if MODEL_PATH.exists():
    file_data = MODEL_PATH.read_bytes()
    actual_hash = hashlib.sha256(file_data).hexdigest()

    st.write("Uploaded file size:", len(file_data))
    st.write("Uploaded SHA256:")
    st.code(actual_hash)

    st.write("Expected SHA256:")
    st.code("8c09f53eca7ae39632578ef760507ad88f24176d6ed808a80c638cf2bd751bdf")

try:
    artifacts = load_model()
except Exception as error:
    st.error("Model could not be loaded.")
    st.code(
        f"Error Type: {type(error).__name__}\n"
        f"Error Details: {error!r}\n\n"
        f"{traceback.format_exc()}"
    )
    st.stop()

# Check environment compatibility
saved_versions = artifacts["versions"]

actual_python = ".".join(platform.python_version().split(".")[:2])
saved_python = ".".join(saved_versions["python"].split(".")[:2])

actual_versions = {
    "scikit_learn": sklearn.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": scipy.__version__,
    "joblib": joblib.__version__
}

version_errors = []

if actual_python != saved_python:
    version_errors.append(
        f"Python expected {saved_python}, running {actual_python}"
    )

for package, actual in actual_versions.items():

    expected = saved_versions[package]

    if actual != expected:
        version_errors.append(
            f"{package}: expected {expected}, running {actual}"
        )

if version_errors:
    st.error("Library version mismatch. Please check requirements.txt.")
    for error in version_errors:
        st.write(error)
    st.stop()

model = artifacts["model"]
encoders = artifacts["encoders"]
features = artifacts["features"]

st.title("🚗 Used Car Price Prediction")

st.write(
    "Predict the estimated price of a used car in Pakistan."
)

st.caption(
    "Selected Machine Learning Model: " + artifacts["model_name"]
)

# Car details form
with st.form("car_details"):

    make = st.selectbox(
        "Car Make",
        encoders["Make"].classes_.tolist()
    )

    model_name = st.selectbox(
        "Car Model",
        encoders["Model"].classes_.tolist()
    )

    version = st.selectbox(
        "Car Version",
        encoders["Version"].classes_.tolist()
    )

    make_year = st.number_input(
        "Manufacturing Year",
        min_value=1980,
        max_value=2026,
        value=2019,
        step=1
    )

    cc = st.number_input(
        "Engine Capacity (CC)",
        min_value=100,
        max_value=10000,
        value=1300,
        step=100
    )

    assembly = st.selectbox(
        "Assembly",
        encoders["Assembly"].classes_.tolist()
    )

    mileage = st.number_input(
        "Mileage (KM)",
        min_value=0,
        max_value=1000000,
        value=60000,
        step=1000
    )

    city = st.selectbox(
        "Registered City",
        encoders["Registered City"].classes_.tolist()
    )

    transmission = st.selectbox(
        "Transmission",
        encoders["Transmission"].classes_.tolist()
    )

    submit = st.form_submit_button("Predict Car Price")

# Prediction
if submit:

    car_data = {
        "Make": make,
        "Model": model_name,
        "Version": version,
        "Make_Year": int(make_year),
        "CC": int(cc),
        "Assembly": assembly,
        "Mileage": int(mileage),
        "Registered City": city,
        "Transmission": transmission
    }

    try:

        encoded_data = {}

        for col, value in car_data.items():

            if col in encoders:

                encoded_data[col] = int(
                    encoders[col].transform([str(value)])[0]
                )

            else:
                encoded_data[col] = value

        input_data = pd.DataFrame(
            [encoded_data],
            columns=features
        )

        prediction = float(model.predict(input_data)[0])

        st.success("Estimated Car Price")

        st.metric(
            label="Price in Pakistani Rupees",
            value=f"PKR {prediction:,.0f}"
        )

        st.caption(
            "This is an estimated price based on the training dataset, "
            "not a guaranteed market price."
        )

    except Exception as error:

        st.error("Prediction failed.")
        st.code(str(error))
