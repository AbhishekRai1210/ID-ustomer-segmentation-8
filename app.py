import pickle
import pandas as pd
import streamlit as st

# Load model files
model = pickle.load(open("customer_segmentation_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

st.title("Customer Segmentation App")

st.write("Enter customer details to identify the customer segment.")

annual_income = st.number_input(
    "Annual Income",
    min_value=0.0,
    value=50000.0
)

purchase_amount = st.number_input(
    "Purchase Amount",
    min_value=0.0,
    value=500.0
)

purchase_frequency = st.number_input(
    "Purchase Frequency",
    min_value=0,
    value=5
)

loyalty_score = st.number_input(
    "Loyalty Score",
    min_value=0.0,
    value=5.0
)

input_data = pd.DataFrame({
    "annual_income": [annual_income],
    "purchase_amount": [purchase_amount],
    "purchase_frequency": [purchase_frequency],
    "loyalty_score": [loyalty_score]
})

input_data = input_data[features]

if st.button("Predict Segment"):
    input_scaled = scaler.transform(input_data)
    cluster = model.predict(input_scaled)[0]

    st.success(f"Customer belongs to Segment: {cluster}")

    if cluster == 0:
        st.info("Segment 0: General customer group")
    elif cluster == 1:
        st.info("Segment 1: Different purchasing behavior group")
    elif cluster == 2:
        st.info("Segment 2: Different purchasing behavior group")
    else:
        st.info("Segment 3: Different purchasing behavior group")