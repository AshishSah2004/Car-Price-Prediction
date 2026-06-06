import streamlit as st
import joblib
import pandas as pd

model = joblib.load("models/car_price_model.pkl")

st.title("🚗 Car Price Prediction System")

st.write("Enter car details to predict selling price")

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

fuel_value = 0 if fuel == "Petrol" else 1

if st.button("Predict Price"):

    input_data = pd.DataFrame({
        "year": [year],
        "km_driven": [km_driven],
        "fuel": [fuel_value]
    })

    prediction = model.predict(input_data)

    st.success(
        f"Estimated Car Price: ₹ {int(prediction[0]):,}"
    )