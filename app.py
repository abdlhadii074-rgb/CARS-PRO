
from pathlib import Path
from urllib.parse import quote

import joblib
import pandas as pd
import streamlit as st


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="APEX Automotive | Pakistan",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model.pkl"


# =========================================================
# 2. LOAD THE EXISTING TRAINED MODEL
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
# 3. PAGE NAVIGATION
# =========================================================
if "current_page" not in st.session_state:
    st.session_state.current_page = "home"

page_param = st.query_params.get("page")

if page_param == "predictor":
    st.session_state.current_page = "predictor"
elif page_param == "home":
    st.session_state.current_page = "home"


def go_to_page(page):
    st.session_state.current_page = page
    st.query_params["page"] = page


# =========================================================
# 4. PREMIUM BLACK / RED CSS
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Orbitron:wght@500;600;700;800&display=swap');

:root {
    --red: #f12b3b;
    --red-light: #ff5965;
    --black: #08090c;
    --panel: #121319;
}

.stApp {
    background:
        radial-gradient(ellipse at 85% 0%, #281015 0%, transparent 38%),
        #08090c;
    color: #f5f5f7;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1300px;
    padding-top: 1rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Orbitron', sans-serif !important;
}

[data-testid="stHeader"] {
    background: transparent;
}

.brand {
    font-family: 'Orbitron', sans-serif;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: 1px;
    padding: 8px 0 15px;
    border-bottom: 1px solid #292a31;
    margin-bottom: 24px;
}

.brand span {
    color: var(--red);
}

.eyebrow {
    color: var(--red-light);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero-banner {
    min-height: 650px;
    width: 100%;
    display: flex;
    align-items: center;
    position: relative;
    overflow: hidden;
    border: 1px solid #34343b;
    border-radius: 18px;
    background-color: #090a0d;
    background-image:
        linear-gradient(
            90deg,
            rgba(5,6,9,.97) 0%,
            rgba(5,6,9,.88) 34%,
            rgba(5,6,9,.48) 66%,
            rgba(5,6,9,.10) 100%
        ),
        linear-gradient(
            0deg,
            rgba(5,6,9,.72),
            transparent 65%
        ),
        url("https://images.unsplash.com/photo-1503376780353-7e6692767b70?auto=format&fit=crop&w=2000&q=90");
    background-size: cover;
    background-position: center 55%;
}

.hero-content {
    position: relative;
    z-index: 2;
    width: 100%;
    max-width: 820px;
    padding: 55px 48px;
}

.hero-heading {
    font-family: 'Orbitron', sans-serif;
    color: #fff;
    font-size: clamp(38px, 5.4vw, 72px);
    font-weight: 800;
    line-height: 1.12;
    letter-spacing: -2px;
    margin: 22px 0;
}

.hero-heading span {
    color: var(--red);
}

.hero-description {
    color: #dedee5;
    font-size: 15px;
    line-height: 1.9;
    max-width: 570px;
    margin-bottom: 30px;
}

.hero-cta {
    display: inline-block;
    padding: 17px 25px;
    background: #ed2939;
    border: 1px solid #ed2939;
    border-radius: 7px;
    color: #fff !important;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1px;
    text-decoration: none !important;
}

.hero-cta:hover {
    background: #ff4655;
    border-color: #ff4655;
}

.hero-meta {
    color: #d1d1d8;
    font-size: 10px;
    letter-spacing: 1.8px;
    line-height: 2.2;
    margin-top: 25px;
}

.feature-card {
    background: linear-gradient(145deg, #17181e, #0e0f13);
    border: 1px solid #2d2e36;
    border-radius: 13px;
    padding: 23px;
    min-height: 165px;
}

.feature-number {
    color: var(--red-light);
    font-family: 'Orbitron', sans-serif;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1px;
}

.feature-title {
    color: #f6f6f8;
    font-size: 14px;
    font-weight: 800;
    margin: 13px 0 9px;
}

.feature-copy {
    color: #a8aab5;
    font-size: 13px;
    line-height: 1.8;
}

.section-card {
    background: #111218;
    border: 1px solid #2c2d35;
    border-radius: 13px;
    padding: 20px;
    margin-bottom: 16px;
}

.result-card {
    background: linear-gradient(135deg, #281015, #111218 80%);
    border: 1px solid #8c2832;
    border-radius: 15px;
    padding: 24px;
    margin-top: 12px;
}

.price {
    color: #ff4a55;
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(27px, 4vw, 43px);
    font-weight: 800;
    overflow-wrap: anywhere;
}

.small-note {
    color: #a3a5af;
    font-size: 12px;
    line-height: 1.8;
}

.footer {
    text-align: center;
    border-top: 1px solid #292a31;
    padding-top: 20px;
    margin-top: 35px;
    color: #8e909b;
    font-size: 11px;
    line-height: 2;
}

div.stButton > button {
    background: #e52838;
    color: white;
    border: 1px solid #e52838;
    border-radius: 8px;
    min-height: 46px;
    font-weight: 800;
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

hr {
    border-color: #30313a;
}

@media (max-width: 700px) {
    .hero-banner {
        min-height: 570px;
        background-position: 60% center;
    }

    .hero-content {
        padding: 30px 22px;
    }

    .hero-heading {
        font-size: clamp(35px, 9vw, 49px);
        letter-spacing: -1px;
    }

    .hero-description {
        font-size: 14px;
    }

    .hero-meta {
        font-size: 9px;
        letter-spacing: 1px;
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 5. NAVIGATION HEADER
# =========================================================
nav_left, nav_right = st.columns([2, 1])

with nav_left:
    st.markdown(
        '<div class="brand">APEX <span>AUTOMOTIVE.</span></div>',
        unsafe_allow_html=True
    )

with nav_right:
    if st.session_state.current_page == "home":
        if st.button("OPEN PREDICTOR →", use_container_width=True):
            go_to_page("predictor")
            st.rerun()
    else:
        if st.button("← BACK TO HOME", use_container_width=True):
            go_to_page("home")
            st.rerun()


# =========================================================
# 6. HOMEPAGE
# IMPORTANT: st.html avoids indented HTML being shown as code.
# =========================================================
if st.session_state.current_page == "home":

    st.html("""
    <div class="hero-banner">
        <div class="hero-content">
            <div class="eyebrow">
                PAKISTAN AUTOMOTIVE INTELLIGENCE
            </div>

            <div class="hero-heading">
                KNOW YOUR<br>
                CAR'S <span>WORTH.</span>
            </div>

            <div class="hero-description">
                More than a price estimate. A smarter way to understand
                your car's value. Explore machine-learning-powered
                used-car valuations built around Pakistani automotive data.
            </div>

            <a class="hero-cta" href="?page=predictor">
                ⚡ &nbsp; EXPLORE YOUR CAR &nbsp; →
            </a>

            <div class="hero-meta">
                DATA-DRIVEN &nbsp; • &nbsp; BUILT FOR PAKISTAN
                <br>
                PRICE ESTIMATES IN PKR
            </div>
        </div>
    </div>
    """)

    st.write("")
    st.write("")
    st.markdown("## ENGINEERED FOR SMARTER DECISIONS")
    st.caption("Three simple steps to explore your car's estimated value.")

    f1, f2, f3 = st.columns(3, gap="medium")

    with f1:
        st.html("""
        <div class="feature-card">
            <div class="feature-number">01 / SELECT</div>
            <div class="feature-title">CHOOSE YOUR CAR</div>
            <div class="feature-copy">
                Select the manufacturer, model, variant and
                manufacturing year of your vehicle.
            </div>
        </div>
        """)

    with f2:
        st.html("""
        <div class="feature-card">
            <div class="feature-number">02 / CONFIGURE</div>
            <div class="feature-title">ADD THE DETAILS</div>
            <div class="feature-copy">
                Enter mileage, engine capacity, assembly,
                transmission and registered city.
            </div>
        </div>
        """)

    with f3:
        st.html("""
        <div class="feature-card">
            <div class="feature-number">03 / DISCOVER</div>
            <div class="feature-title">GET YOUR ESTIMATE</div>
            <div class="feature-copy">
                Receive a machine-learning price estimate
                in Pakistani rupees.
            </div>
        </div>
        """)

    st.markdown("---")
    st.markdown("## THE MODEL")

    m1, m2, m3 = st.columns(3)
    m1.metric("R² SCORE", f"{metrics['r2'] * 100:.2f}%")
    m2.metric("MEAN ABSOLUTE ERROR", f"PKR {metrics['mae']:,.0f}")
    m3.metric("CURRENCY", "PKR")

    st.caption(
        "R² measures model fit on the evaluation dataset. "
        "It does not guarantee the same accuracy for every vehicle."
    )

    if st.button("START YOUR VALUATION →", use_container_width=True):
        go_to_page("predictor")
        st.rerun()

    st.html("""
    <div class="footer">
        APEX AUTOMOTIVE · PAKISTAN EDITION<br>
        MACHINE-LEARNING ESTIMATES, NOT GUARANTEED SELLING PRICES.
    </div>
    """)


# =========================================================
# 7. PREDICTOR PAGE
# =========================================================
else:
    st.markdown(
        '<div class="eyebrow">APEX AUTOMOTIVE / PRICE LAB</div>',
        unsafe_allow_html=True
    )
    st.markdown("## Configure your vehicle")
    st.caption("Enter your vehicle details to estimate its value in PKR.")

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

        assembly = st.selectbox("Assembly", ["Local", "Imported"])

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

        cities = [
            "Islamabad", "Rawalpindi", "Lahore", "Karachi",
            "Peshawar", "Faisalabad", "Multan", "Other"
        ]
        city = st.selectbox("Registered city", cities)

        transmission = st.selectbox(
            "Transmission", ["Automatic", "Manual"]
        )

    st.markdown("---")

    if st.button("⚡ PREDICT ESTIMATED PRICE", use_container_width=True):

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

            result_col, detail_col = st.columns([1.15, 1], gap="large")

            with result_col:
                # Search-based reference image for the selected car.
                # The external image provider may return a different trim/model.
                image_query = quote(
                    f"{year} {make} {car_model} car exterior"
                )
                image_url = (
                    "https://tse1.mm.bing.net/th"
                    f"?q={image_query}&w=1000&h=600&c=7&rs=1&p=0"
                )

                try:
                    st.image(
                        image_url,
                        caption=f"{year} {make} {car_model} — reference image",
                        use_container_width=True
                    )
                except Exception:
                    st.caption(
                        f"Selected vehicle: {year} {make} {car_model}"
                    )

                st.html(f"""
                <div class="result-card">
                    <div class="eyebrow">PREDICTED MARKET VALUE</div>
                    <div class="price">PKR {predicted_price:,.0f}</div>
                    <p style="color:#c5c5ce;line-height:1.8;">
                        Estimated using the selected vehicle details.
                    </p>
                </div>
                """)

            with detail_col:
                st.html('<div class="section-card">')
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

    st.html("""
    <div class="footer">
        APEX AUTOMOTIVE · PRICE LAB · PAKISTAN<br>
        Built with Python, Pandas, Streamlit and Scikit-learn.
    </div>
    """)
