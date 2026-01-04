import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge

# ---------------------------------
# Page Config
# ---------------------------------
st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🍔",
    layout="centered"
)

st.title("🍔 Food Delivery Time Predictor")
st.write("Estimate food delivery time using regression techniques.")

# ---------------------------------
# Create Dataset (Simulated)
# ---------------------------------
data = {
    "Distance": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Traffic": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],   # 1=Low, 5=High
    "Orders": [1, 2, 2, 3, 3, 4, 4, 5, 5, 6],
    "Weather": [1, 1, 2, 2, 2, 3, 3, 3, 4, 4],  # 1=Clear, 4=Rainy
    "Rating": [4.5, 4.7, 4.6, 4.4, 4.3, 4.2, 4.1, 4.0, 3.9, 3.8],
    "DeliveryTime": [15, 18, 22, 25, 28, 32, 36, 40, 45, 50]
}

df = pd.DataFrame(data)

X = df.drop("DeliveryTime", axis=1)
y = df["DeliveryTime"]

# ---------------------------------
# Train Model (Ridge Regression)
# ---------------------------------
model = Ridge()
model.fit(X, y)

# ---------------------------------
# User Inputs
# ---------------------------------
st.subheader("📦 Enter Order Details")

distance = st.slider("Distance (km)", 0.5, 15.0, 3.0)
traffic = st.slider("Traffic Level (1 = Low, 5 = High)", 1, 5, 2)
orders = st.slider("Number of Active Orders", 1, 10, 3)
weather = st.slider("Weather Condition (1 = Clear, 4 = Rainy)", 1, 4, 2)
rating = st.slider("Restaurant Rating", 3.0, 5.0, 4.5)

# ---------------------------------
# Prediction
# ---------------------------------
if st.button("Predict Delivery Time"):
    input_data = np.array([[distance, traffic, orders, weather, rating]])
    prediction = model.predict(input_data)[0]

    st.success(f"⏱️ Estimated Delivery Time: **{prediction:.2f} minutes**")

# ---------------------------------
# Footer
# ---------------------------------
st.markdown("---")
st.caption("Mini Project | Regression & Ensemble Methods")
