
from pathlib import Path
from urllib.parse import quote

import joblib
import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="APEX Automotive | Pakistan",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model.pkl"


# =========================================================
# LOAD EXISTING MODEL
# =========================================================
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


# =========================================================
# SESSION NAVIGATION
# =========================================================
if "current_page" not in st.session_state:
    st.session_state.current_page = "home"


def go_home():
    st.session_state.current_page = "home"


def go_predictor():
    st.session_state.current_page = "predictor"


# =========================================================
# IMAGE HELPER
# =========================================================
def get_car_image_url(make, car_model, year):
    search = quote(f"{year} {make} {car_model} car exterior")
    return (
        f"https://tse1.mm.bing.net/th"
        f"?q={search}&w=1000&h=600&c=7&rs=1&p=0"
    )


# =========================================================
# GLOBAL DESIGN
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Orbitron:wght@500;600;700;800&display=swap');

:root {
    --red: #f12b3b;
    --red-light: #ff5360;
    --black: #08090c;
    --panel: #111218;
    --muted: #a9abb6;
}

.stApp {
    background:
        radial-gradient(ellipse at 80% 0%, #241015 0%, transparent 35%),
        #08090c;
    color: #f5f5f7;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1220px;
    padding-top: 1.4rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Orbitron', sans-serif !important;
    letter-spacing: -0.5px;
}

p, label, span {
    font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #101116;
}

.brand {
    font-family: 'Orbitron', sans-serif;
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 1px;
    color: white;
}

.brand span {
    color: var(--red);
}

.topline {
    border-bottom: 1px solid #292a31;
    padding: 8px 0 17px 0;
    margin-bottom: 26px;
}

.eyebrow {
    color: var(--red-light);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(35px, 5.8vw, 72px);
    font-weight: 800;
    line-height: 1.08;
    letter-spacing: -2px;
    margin: 16px 0;
    color: white;
}

.hero-title span {
    color: var(--red);
}

.hero-copy {
    max-width: 650px;
    color: #b6b7c1;
    font-size: 16px;
    line-height: 1.9;
}

.hero-panel {
    border: 1px solid #34343b;
    border-left: 3px solid var(--red);
    border-radius: 13px;
    background: linear-gradient(135deg, #17181e, #0d0e12);
    padding: 22px;
    margin: 14px 0;
}

.feature-card {
    border: 1px solid #2b2c34;
    background: linear-gradient(145deg, #15161c, #0e0f13);
    padding: 22px;
    border-radius: 13px;
    min-height: 160px;
}

.feature-number {
    color: var(--red);
    font-family: 'Orbitron', sans-serif;
    font-size: 23px;
    font-weight: 800;
}

.feature-title {
    color: #f6f6f8;
    font-size: 16px;
    font-weight: 800;
    margin: 10px 0 6px;
}

.feature-copy {
    color: #a8aab5;
    font-size: 13px;
    line-height: 1.7;
}

.result-card {
    background: linear-gradient(135deg, #281015, #111218 80%);
    border: 1px solid #8c2832;
    border-radius: 15px;
    padding: 24px;
    margin-top: 14px;
}

.price {
    color: #ff4a55;
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(27px, 4vw, 43px);
    font-weight: 800;
    overflow-wrap: anywhere;
}

.section-card {
    background: #111218;
    border: 1px solid #2c2d35;
    border-radius: 13px;
    padding: 20px;
    margin-bottom: 16px;
}

.small-note {
    color: #999ba6;
    font-size: 12px;
    line-height: 1.8;
}

div.stButton > button {
    background: #e52838;
    color: white;
    border: 1px solid #e52838;
    border-radius: 8px;
    min-height: 46px;
    font-weight: 800;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: #ff4050;
    color: white;
    border-color: #ff4050;
}

[data-testid="stMetric"] {
    background: #13141a;
    border: 1px solid #2b2c34;
    padding: 14px;
    border-radius: 10px;
}

[data-testid="stMetricValue"] {
    color: #ff5360;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #15161c;
}

hr {
    border-color: #30313a;
}

.footer {
    text-align: center;
    border-top: 1px solid #292a31;
    padding-top: 20px;
    margin-top: 35px;
    color: #8e909b;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# SHARED HEADER
# =========================================================
header_left, header_right = st.columns([2, 1])

with header_left:
    st.markdown(
        '<div class="topline">'
        '<div class="brand">APEX <span>AUTOMOTIVE.</span></div>'
        '</div>',
        unsafe_allow_html=True
    )

with header_right:
    st.markdown('<div class="topline">', unsafe_allow_html=True)

    if st.session_state.current_page == "home":
        if st.button("OPEN PREDICTOR  →", use_container_width=True):
            go_predictor()
            st.rerun()
    else:
        if st.button("← BACK TO HOME", use_container_width=True):
            go_home()
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# HOME PAGE
# =========================================================
if st.session_state.current_page == "home":

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.markdown(
            '<div class="eyebrow">PAKISTAN AUTOMOTIVE INTELLIGENCE</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="hero-title">'
            'KNOW YOUR<br>'
            'CAR\'S <span>WORTH.</span>'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="hero-copy">'
            'A smarter way to explore used-car valuations. '
            'Choose your vehicle, enter its details, and discover '
            'an estimated price powered by machine learning and '
            'Pakistani automotive listing data.'
            '</div>',
            unsafe_allow_html=True
        )

        st.write("")

        if st.button(
            "⚡  EXPLORE YOUR CAR",
            use_container_width=True
        ):
            go_predictor()
            st.rerun()

        st.markdown(
            '<p class="small-note">'
            'FAST  •  DATA-DRIVEN  •  PRICE ESTIMATES IN PKR'
            '</p>',
            unsafe_allow_html=True
        )

    with right:
        st.image(
            "https://images.unsplash.com/photo-1503376780353-7e6692767b70",
            use_container_width=True
        )

        st.markdown(
            '<div class="hero-panel">'
            '<div class="eyebrow">THE APEX DIFFERENCE</div>'
            '<h3 style="margin-bottom:8px;">Driven by data.</h3>'
            '<p style="color:#b6b7c1;line-height:1.8;">'
            'A machine-learning model estimates vehicle prices '
            'from characteristics such as model, year, mileage, '
            'engine capacity and assembly.'
            '</p>'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("## BUILT FOR SMARTER DECISIONS")
    st.caption(
        "A simple experience for exploring estimated used-car values in Pakistan."
    )

    f1, f2, f3 = st.columns(3, gap="medium")

    with f1:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-number">01</div>'
            '<div class="feature-title">SELECT YOUR VEHICLE</div>'
            '<div class="feature-copy">'
            'Choose the manufacturer, model, variant and year '
            'to describe your car.'
            '</div></div>',
            unsafe_allow_html=True
        )

    with f2:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-number">02</div>'
            '<div class="feature-title">ADD VEHICLE DETAILS</div>'
            '<div class="feature-copy">'
            'Enter engine capacity, mileage, transmission, '
            'assembly and registered city.'
            '</div></div>',
            unsafe_allow_html=True
        )

    with f3:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-number">03</div>'
            '<div class="feature-title">GET YOUR ESTIMATE</div>'
            '<div class="feature-copy">'
            'View a machine-learning price estimate in Pakistani '
            'rupees with a summary of your selected car.'
            '</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("## MODEL SNAPSHOT")

    m1, m2, m3 = st.columns(3)

    m1.metric("R² SCORE", f"{metrics['r2'] * 100:.2f}%")
    m2.metric("MEAN ABSOLUTE ERROR", f"PKR {metrics['mae']:,.0f}")
    m3.metric("CURRENCY", "PKR")

    st.caption(
        "R² describes model fit on the evaluation dataset. "
        "It does not mean every prediction is accurate to that percentage."
    )

    st.markdown(
        '<div class="footer">'
        'APEX AUTOMOTIVE · PAKISTAN EDITION<br>'
        'Machine-learning estimates are not guaranteed selling prices.'
        '</div>',
        unsafe_allow_html=True
    )


# =========================================================
# PREDICTOR PAGE
# =========================================================
else:

    st.markdown(
        '<div class="eyebrow">APEX AUTOMOTIVE / PRICE LAB</div>',
        unsafe_allow_html=True
    )
    st.markdown("## Configure your vehicle")
    st.caption(
        "Enter the vehicle details below to estimate its value in PKR."
    )

    col1, col2 = st.columns(2, gap="large")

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

            result_col, detail_col = st.columns(
                [1.15, 1],
                gap="large"
            )

            with result_col:
                image_url = get_car_image_url(
                    make, car_model, int(year)
                )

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
                        <p style="color:#c5c5ce;line-height:1.8;">
                        Estimated using the selected vehicle details.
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
                "Actual prices depend on vehicle condition, accident history, "
                "documents, location and current market demand."
            )

        except Exception as exc:
            st.error("Prediction failed. Please check the input values.")
            st.exception(exc)

    st.markdown("---")
    st.markdown("## MODEL PERFORMANCE")

    m1, m2, m3 = st.columns(3)

    m1.metric("R² SCORE", f"{metrics['r2'] * 100:.2f}%")
    m2.metric("MEAN ABSOLUTE ERROR", f"PKR {metrics['mae']:,.0f}")
    m3.metric("RMSE", f"PKR {metrics['rmse']:,.0f}")

    st.markdown(
        '<div class="footer">'
        'APEX AUTOMOTIVE · PRICE LAB · PAKISTAN<br>'
        'Built with Python, Pandas, Streamlit and Scikit-learn.'
        '</div>',
        unsafe_allow_html=True
    )
