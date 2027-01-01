"""Streamlit app: House Price Prediction System.
Run with:  streamlit run app.py   (after running house_price_prediction.py once to create the model)
"""
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH, METRICS_PATH = BASE / "model" / "house_price_model.pkl", BASE / "model" / "metrics.json"

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def fmt_price(lakhs: float) -> str:
    return f"₹{lakhs / 100:.2f} crore" if lakhs >= 100 else f"₹{lakhs:.1f} lakhs"


st.title("🏠 House Price Predictor")
st.caption("A Linear Regression model trained on 3,000 Chennai-style property listings (synthetic data).")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python house_price_prediction.py` first to train and save the model.")
    st.stop()

model = load_model()
locations = list(model.named_steps["prep"].named_transformers_["cat"].categories_[0])
metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}

st.subheader("Enter the property details")
c1, c2 = st.columns(2)
with c1:
    location = st.selectbox("Location", locations, index=locations.index("Adyar") if "Adyar" in locations else 0)
    area = st.slider("Area (sq ft)", 400, 3500, 1400, step=50)
    bedrooms = st.slider("Bedrooms", 1, 5, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)
with c2:
    age = st.slider("Age of the house (years)", 0, 40, 5)
    metro = st.slider("Distance to metro (km)", 0.2, 10.0, 2.0, step=0.1)
    furnishing = st.selectbox("Furnishing", ["Unfurnished", "Semi-furnished", "Fully-furnished"], index=1)
    parking = st.checkbox("Parking available", value=True)

if st.button("Predict price", type="primary", use_container_width=True):
    house = pd.DataFrame([{"location": location, "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
                           "age_years": age, "parking": int(parking), "furnishing": furnishing,
                           "metro_distance_km": metro}])
    price = max(float(model.predict(house)[0]), 1.0)
    mae = metrics.get("mae", 0)

    st.success("Prediction ready")
    st.metric("Estimated price", fmt_price(price))
    m1, m2 = st.columns(2)
    m1.metric("Price per sq ft", f"₹{price * 100000 / area:,.0f}")
    if mae:
        m2.metric("Likely range", f"{fmt_price(max(price - mae, 1))} – {fmt_price(price + mae)}")
        st.caption(f"The range is the price ± the model's average error (₹{mae} lakhs).")

if metrics:
    with st.expander("📊 About the model"):
        st.write(f"**Algorithm:** Linear Regression (scikit-learn) · **Trained on:** {metrics['houses']:,} houses")
        a, b, c = st.columns(3)
        a.metric("R² score", metrics["r2"])
        b.metric("MAE", f"₹{metrics['mae']} L")
        c.metric("RMSE", f"₹{metrics['rmse']} L")
        st.caption("Prices are in lakhs (1 lakh = 100,000 rupees; 100 lakhs = 1 crore). Data is synthetic, for learning purposes only.")
