import streamlit as st
import joblib
import numpy as np

# -----------------------------
# Load trained components
# -----------------------------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
FEATURES = joblib.load("features.pkl")

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Cybersecurity Traffic Classifier", layout="centered")
st.title("🔐 Cybersecurity Traffic Classifier")
st.write("Detect whether network traffic is **Normal** or an **Attack**")

st.subheader("Enter Feature Values")

user_input = []

for feature in FEATURES:
    val = st.number_input(
        label=feature,
        value=0.0,
        step=1.0
    )
    user_input.append(val)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🚀 Predict"):
    input_array = np.array(user_input).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)[0]

    if prediction == 0:
        st.success("✅ Normal Traffic")
    else:
        st.error("🚨 Attack Detected")
