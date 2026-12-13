import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗"
)

@st.cache_resource
def load_model():
    return joblib.load("CarPriceModel.pkl")

artifacts = load_model()

model = artifacts["model"]
encoders = artifacts["encoders"]
features = artifacts["features"]

st.title("🚗 Used Car Price Prediction")
st.write("Predict the estimated price of a used car in Pakistan.")

with st.form("car_form"):

    make = st.selectbox("Car Make", encoders["Make"].classes_)
    model_name = st.selectbox("Car Model", encoders["Model"].classes_)
    version = st.selectbox("Version", encoders["Version"].classes_)

    make_year = st.number_input(
        "Manufacturing Year", 1980, 2026, 2019
    )

    cc = st.number_input("Engine Capacity (CC)", 100, 10000, 1300)

    assembly = st.selectbox(
        "Assembly", encoders["Assembly"].classes_
    )

    mileage = st.number_input(
        "Mileage (KM)", 0, 1000000, 60000
    )

    city = st.selectbox(
        "Registered City", encoders["Registered City"].classes_
    )

    transmission = st.selectbox(
        "Transmission", encoders["Transmission"].classes_
    )

    submit = st.form_submit_button("Predict Car Price")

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

    encoded_data = {}

    for col, value in car_data.items():

        if col in encoders:
            encoded_data[col] = encoders[col].transform(
                [str(value)]
            )[0]
        else:
            encoded_data[col] = value

    input_data = pd.DataFrame(
        [encoded_data],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    st.success(
        f"Estimated Car Price: PKR {prediction:,.0f}"
    )

    st.caption("This prediction is an estimate, not a guaranteed market price.")