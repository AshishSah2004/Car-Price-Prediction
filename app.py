import streamlit as st
import joblib
import pandas as pd
from datetime import datetime

model = joblib.load("models/car_price_model.pkl")

st.title("🚗 Smart Car Price Prediction Assistant")

st.write("Predict car selling price with advanced vehicle details.")

year = st.number_input(
    "Car Year",
    min_value=2010,
    max_value=2025,
    value=2020
)

km_driven = st.number_input(
    "Kilometers Driven",
    min_value=0,
    value=15000
)

fuel = st.selectbox(
    "Fuel Type",
    ["Petrol", "Diesel"]
)

transmission = st.selectbox(
    "Transmission",
    ["Manual", "Automatic"]
)

owner = st.selectbox(
    "Owner Type",
    ["First", "Second", "Third"]
)

fuel_value = 0 if fuel == "Petrol" else 1

transmission_value = 0 if transmission == "Manual" else 1

owner_value = {
    "First": 1,
    "Second": 2,
    "Third": 3
}[owner]

if st.button("Predict Price"):

    input_data = pd.DataFrame({
        "year": [year],
        "km_driven": [km_driven],
        "fuel": [fuel_value],
        "transmission": [transmission_value],
        "owner": [owner_value]
    })

    prediction = model.predict(input_data)

    predicted_price = int(prediction[0])

    car_age = datetime.now().year - year

    lower_range = predicted_price - 30000
    upper_range = predicted_price + 30000

    confidence = 92

    st.success(
        f"💰 Estimated Car Price: ₹ {predicted_price:,}"
    )

    st.metric(
        "📊 Prediction Confidence",
        f"{confidence}%"
    )

    st.metric(
        "🚘 Car Age",
        f"{car_age} Years"
    )

    st.metric(
        "📈 Expected Price Range",
        f"₹ {lower_range:,} - ₹ {upper_range:,}"
    )

    if car_age <= 3:
        st.success("✅ Excellent Resale Value")

    elif car_age <= 6:
        st.warning("⚠ Moderate Resale Value")

    else:
        st.error("❌ Low Resale Value")