import streamlit as st
import requests

API_URL = "http://api:8000/predict"

st.title("🧠 MLOps Model Prediction")

features = []
for i in range(30):
    features.append(st.number_input(f"Feature {i}", value=0.0))

if st.button("Predict"):
    response = requests.post(
        API_URL,
        json={"features": features}
    )
    if response.status_code == 200:
        st.success(f"Prediction: {response.json()['prediction']}")
    else:
        st.error("API error")
