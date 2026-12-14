from pathlib import Path
import pandas as pd
import joblib
import streamlit as st

st.set_page_config(
    page_title="Smart Car Evaluation AI",
    page_icon="🚗",
    layout="centered"
)

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.pkl"
    return joblib.load(model_path)

model = load_model()

st.title("Smart Car Evaluation AI 🚗")
st.write(
    "Enter the car characteristics below to predict "
    "its acceptability category."
)

with st.form("car_form"):
    buying = st.selectbox(
        "Buying Price", ["low", "med", "high", "vhigh"]
    )
    maint = st.selectbox(
        "Maintenance Cost", ["low", "med", "high", "vhigh"]
    )
    doors = st.selectbox(
        "Number of Doors", ["2", "3", "4", "5more"]
    )
    persons = st.selectbox(
        "Passenger Capacity", ["2", "4", "more"]
    )
    lug_boot = st.selectbox(
        "Luggage Boot Size", ["small", "med", "big"]
    )
    safety = st.selectbox(
        "Safety Level", ["low", "med", "high"]
    )

    submitted = st.form_submit_button("Predict")

if submitted:
    input_data = pd.DataFrame([{
        "buying": buying,
        "maint": maint,
        "doors": doors,
        "persons": persons,
        "lug_boot": lug_boot,
        "safety": safety
    }])

    prediction = model.predict(input_data)[0]

    labels = {
        "unacc": "Unacceptable",
        "acc": "Acceptable",
        "good": "Good",
        "vgood": "Very Good"
    }

    st.subheader("Prediction Result")

    if prediction == "unacc":
        st.warning(labels[prediction])
    elif prediction == "acc":
        st.info(labels[prediction])
    else:
        st.success(labels[prediction])

    st.write("Predicted category:", prediction)

    probabilities = model.predict_proba(input_data)[0]

    st.subheader("Class Probabilities")

    for label, probability in zip(
        model.classes_, probabilities
    ):
        st.write(
            f"{labels[label]}: {probability * 100:.2f}%"
        )
