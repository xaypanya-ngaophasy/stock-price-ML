import streamlit as st
import pickle
import numpy as np

# Load trained model
model = pickle.load(open("stock_model.pkl", "rb"))

st.title("📈 Stock Price Prediction App")

st.markdown("Enter stock indicators to predict closing price:")

prev_close = st.number_input("Previous Close Price", value=150.0)
ma5 = st.number_input("5-Day Moving Average", value=150.0)
ma10 = st.number_input("10-Day Moving Average", value=150.0)
volume = st.number_input("Volume", value=1_000_000)

if st.button("Predict"):
    features = np.array([[prev_close, ma5, ma10, volume]])
    prediction = model.predict(features)[0]
    st.success(f"Predicted Closing Price: ${prediction:.2f}")
