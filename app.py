from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# Keep the page settings at the top of the file.
st.set_page_config(
    page_title="Taiwan House Price Estimator",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = Path(__file__).resolve().parent / "house_price_model.pkl"


@st.cache_resource
def load_model():
    """Load the trained Linear Regression model once per app session."""
    return joblib.load(MODEL_PATH)


# A small amount of CSS keeps the page tidy without adding extra UI packages.
st.markdown(
    """
    <style>
        .block-container {max-width: 1120px; padding-top: 2.2rem; padding-bottom: 3rem;}
        .hero {
            padding: 1.8rem 2rem;
            border: 1px solid #e5e9ef;
            border-radius: 18px;
            background: linear-gradient(115deg, #f5f8fc 0%, #edf5f4 100%);
            margin-bottom: 1.5rem;
        }
        .eyebrow {color: #28766d; font-size: .78rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;}
        .hero h1 {color: #172b3a; margin: .35rem 0 .45rem 0; font-size: 2.1rem;}
        .hero p {color: #526273; margin: 0; font-size: 1rem;}
        .section-card {
            border: 1px solid #e6eaf0;
            border-radius: 14px;
            padding: 1.2rem 1.3rem .6rem 1.3rem;
            background: #ffffff;
        }
        div.stButton > button[kind="primary"] {
            background: #28766d; border: 1px solid #28766d; border-radius: 9px;
            padding: .65rem 1.1rem; font-weight: 650;
        }
        div.stButton > button[kind="primary"]:hover {background: #1f625b; border-color: #1f625b;}
        .result-label {color: #536474; font-size: .9rem; margin-bottom: .2rem;}
        .result-value {color: #173b37; font-size: 2rem; font-weight: 750;}
        .footnote {color: #6b7785; font-size: .82rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Machine learning · Linear Regression</div>
        <h1>House Price Estimator</h1>
        <p>Enter a few details about a property in the dataset area to get an estimated unit price.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("About this project")
    st.write(
        "This app uses a Linear Regression model trained on the Taiwan Real Estate Valuation dataset."
    )
    st.caption("Dataset size: 414 records · Model inputs: 6 features")
    st.divider()
    st.caption("The estimate is a model result, not an official property valuation.")

try:
    model = load_model()
except Exception as exc:
    st.error(
        "The trained model could not be loaded. Check that "
        "`house_price_model.pkl` is in the same folder as `app.py`."
    )
    st.exception(exc)
    st.stop()

st.subheader("Property details")
st.caption("The input limits below follow the range of values in the training dataset.")

with st.form("property_details"):
    left, right = st.columns(2, gap="large")

    with left:
        transaction_date = st.number_input(
            "Transaction date",
            min_value=2012.667,
            max_value=2013.583,
            value=2013.000,
            step=0.001,
            format="%.3f",
            help="The dataset records dates as decimal years.",
        )
        house_age = st.number_input(
            "House age (years)",
            min_value=0.0,
            max_value=43.8,
            value=10.0,
            step=0.5,
        )
        mrt_distance = st.number_input(
            "Distance to nearest MRT station (metres)",
            min_value=23.383,
            max_value=6488.021,
            value=500.0,
            step=10.0,
        )

    with right:
        convenience_stores = st.number_input(
            "Nearby convenience stores",
            min_value=0,
            max_value=10,
            value=5,
            step=1,
        )
        latitude = st.number_input(
            "Latitude",
            min_value=24.93207,
            max_value=25.01459,
            value=24.97000,
            step=0.00001,
            format="%.5f",
        )
        longitude = st.number_input(
            "Longitude",
            min_value=121.47353,
            max_value=121.56627,
            value=121.53000,
            step=0.00001,
            format="%.5f",
        )

    submitted = st.form_submit_button("Estimate house price", type="primary", use_container_width=True)

if submitted:
    input_data = pd.DataFrame(
        [[transaction_date, house_age, mrt_distance, convenience_stores, latitude, longitude]],
        columns=[
            "X1 transaction date",
            "X2 house age",
            "X3 distance to the nearest MRT station",
            "X4 number of convenience stores",
            "X5 latitude",
            "X6 longitude",
        ],
    )

    try:
        prediction = float(model.predict(input_data)[0])
        st.divider()
        st.markdown('<div class="result-label">Estimated house price of unit area</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-value">{prediction:,.2f}</div>', unsafe_allow_html=True)
        st.success("Prediction completed.")
        st.caption("Unit: 10,000 New Taiwan Dollars per Ping, matching the dataset target.")
    except Exception as exc:
        st.error("The prediction could not be calculated. Please check the entered values.")
        st.exception(exc)

st.divider()
st.markdown(
    '<p class="footnote">Built with Python, Pandas, Scikit-learn and Streamlit. '
    'Predictions are estimates based on the patterns in the training data.</p>',
    unsafe_allow_html=True,
)
