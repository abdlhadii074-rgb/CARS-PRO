
from pathlib import Path
from urllib.parse import quote

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Smart Car Price Predictor | Pakistan",
    page_icon="🚗",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model.pkl"


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


try:
    artifact = load_artifact()
    model = artifact["model"]
    features = artifact["features"]
    numeric_cols = artifact["numeric_cols"]
    categorical_cols = artifact["categorical_cols"]
    make_model_map = artifact["make_model_map"]
    model_version_map = artifact["model_version_map"]
    metrics = artifact["metrics"]

    year_min, year_max = artifact["year_range"]
    cc_min, cc_max = artifact["cc_range"]
    mileage_min, mileage_max = artifact["mileage_range"]

except Exception as exc:
    st.error("Could not load model.pkl. Check the model and library versions.")
    st.exception(exc)
    st.stop()


# Car image URL based on the selected manufacturer and model.
# The URL changes whenever the selected car changes.
def get_car_image_url(make, car_model, year):
    search_query = quote(
        f"{year} {make} {car_model} car exterior"
    )

    return (
        f"https://tse1.mm.bing.net/th"
        f"?q={search_query}&w=1000&h=600&c=7&rs=1&p=0"
    )


# Premium dark motorsport styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Orbitron:wght@500;600;700;800&display=swap');

.stApp {
    background: #08090c;
    color: #f5f5f5;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Orbitron', sans-serif !important;
}

.hero {
    padding: 34px 28px;
    border: 1px solid #34343b;
    border-top: 3px solid #f02b38;
    border-radius: 16px;
    background: linear-gradient(125deg, #17181e 0%, #0b0c10 70%);
    margin-bottom: 25px;
}

.eyebrow {
    color: #ff4a55;
    letter-spacing: 3px;
    font-weight: 800;
    font-size: 12px;
}

.hero h1 {
    font-size: clamp(27px, 4vw, 44px);
    line-height: 1.18;
    margin: 12px 0;
}

.hero p {
    color: #b8bac4;
    font-size: 16px;
}

.section-card {
    background: #111218;
    border: 1px solid #2c2d35;
    border-radius: 13px;
    padding: 20px;
    margin-bottom: 16px;
}

.result-card {
    background: linear-gradient(135deg, #241014, #111218 75%);
    border: 1px solid #8c2832;
    border-radius: 16px;
    padding: 25px;
    margin-top: 14px;
}

.price {
    color: #ff4a55;
    font-size: clamp(30px, 4vw, 43px);
    font-weight: 800;
    font-family: 'Orbitron', sans-serif;
}

.small-note {
    color: #a9abb5;
    font-size: 12px;
}

div.stButton > button {
    background: #e52838;
    color: white;
    border: 0;
    border-radius: 9px;
    min-height: 48px;
    font-weight: 800;
    width: 100%;
}

div.stButton > button:hover {
    background: #ff4050;
    color: white;
}

[data-testid="stMetric"] {
    background: #13141a;
    border: 1px solid #2b2c34;
    padding: 14px;
    border-radius: 10px;
}

hr {
    border-color: #30313a;
}
</style>
""", unsafe_allow_html=True)


# Header
st.markdown("""
<div class="hero">
    <div class="eyebrow">PAKISTAN AUTOMOTIVE INTELLIGENCE</div>
    <h1>SMART CAR PRICE<br>PREDICTOR</h1>
    <p>
        Explore an estimated used-car value using a machine-learning
        model trained on Pakistani car listings.
    </p>
</div>
""", unsafe_allow_html=True)


# Vehicle inputs
st.markdown("## Configure your vehicle")
st.caption(
    "Select your vehicle details to generate an estimated price in PKR."
)

col1, col2 = st.columns(2)

with col1:
    makes = sorted(make_model_map.keys())
    make = st.selectbox("Car manufacturer", makes)

    models = make_model_map.get(make, [])

    if not models:
        st.error("No models are available for this manufacturer.")
        st.stop()

    car_model = st.selectbox("Car model", models)

    version_key = f"{make}|||{car_model}"
    versions = model_version_map.get(version_key, [])

    if not versions:
        versions = ["Unknown"]

    version = st.selectbox("Variant / version", versions)

    year = st.number_input(
        "Manufacturing year",
        min_value=int(year_min),
        max_value=int(year_max),
        value=int(min(max(year_max, year_min), 2020)),
        step=1
    )

    assembly = st.selectbox(
        "Assembly",
        ["Local", "Imported"]
    )

with col2:
    cc = st.number_input(
        "Engine capacity (CC)",
        min_value=max(1, int(cc_min)),
        max_value=max(int(cc_min), int(cc_max)),
        value=min(max(1300, int(cc_min)), int(cc_max)),
        step=100
    )

    mileage = st.number_input(
        "Mileage (km)",
        min_value=0,
        max_value=max(1000000, int(mileage_max)),
        value=min(50000, max(1000000, int(mileage_max))),
        step=1000
    )

    cities = sorted([
        "Islamabad",
        "Rawalpindi",
        "Lahore",
        "Karachi",
        "Peshawar",
        "Faisalabad",
        "Multan",
        "Other"
    ])

    city = st.selectbox("Registered city", cities)

    transmission = st.selectbox(
        "Transmission",
        ["Automatic", "Manual"]
    )


st.markdown("---")


if st.button(
    "⚡ PREDICT ESTIMATED PRICE",
    use_container_width=True
):
    row = {
        "Make": make,
        "Model": car_model,
        "Version": version,
        "Make_Year": int(year),
        "CC": int(cc),
        "Assembly": assembly,
        "Mileage": int(mileage),
        "Registered City": city,
        "Transmission": transmission
    }

    try:
        input_df = pd.DataFrame([row])[features]
        predicted_price = float(model.predict(input_df)[0])

        st.markdown("## Your estimated valuation")

        result_col, detail_col = st.columns([1.15, 1])

        with result_col:
            # NEW: car-specific image search instead of a fixed Porsche image
            image_url = get_car_image_url(make, car_model, year)

            st.image(
                image_url,
                caption=f"{year} {make} {car_model} — reference image",
                use_container_width=True
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="eyebrow">PREDICTED MARKET VALUE</div>
                    <div class="price">PKR {predicted_price:,.0f}</div>
                    <p style="color:#c5c5ce">
                    Machine-learning estimate based on the selected details.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with detail_col:
            st.markdown(
                '<div class="section-card">',
                unsafe_allow_html=True
            )

            st.markdown("### Vehicle summary")
            st.write(f"**Manufacturer:** {make}")
            st.write(f"**Model:** {car_model}")
            st.write(f"**Variant:** {version}")
            st.write(f"**Year:** {year}")
            st.write(f"**Engine:** {cc:,} CC")
            st.write(f"**Mileage:** {mileage:,} km")
            st.write(f"**Assembly:** {assembly}")
            st.write(f"**Transmission:** {transmission}")
            st.write(f"**City:** {city}")

            st.markdown("</div>", unsafe_allow_html=True)

        st.info(
            "This is a model estimate, not a guaranteed selling price. "
            "Actual prices depend on condition, accident history, documents, "
            "location and current market demand."
        )

    except Exception as exc:
        st.error("Prediction failed. Please check the input values.")
        st.exception(exc)


# Model information
st.markdown("---")
st.markdown("## Model performance")
st.caption(
    "Evaluation on the held-out test dataset from the training run."
)

m1, m2, m3 = st.columns(3)

m1.metric("R² score", f"{metrics['r2'] * 100:.2f}%")
m2.metric("Mean absolute error", f"PKR {metrics['mae']:,.0f}")
m3.metric("RMSE", f"PKR {metrics['rmse']:,.0f}")

st.markdown("""
<div class="small-note">
Built with Python, Pandas and Scikit-learn · Random Forest Regression
<br>Dataset: Pakistani used-car listings · Currency: PKR
</div>
""", unsafe_allow_html=True)
