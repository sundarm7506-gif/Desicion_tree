import streamlit as st
import joblib
import numpy as np

model = joblib.load("medical_decision_tree_model.pkl")

st.set_page_config(page_title="Medical Disease Prediction", layout="centered")

st.title("🏥 Medical Disease Prediction App")
st.write("### Decision Tree Classifier")

age = st.number_input("Age", min_value=0, max_value=100, value=30)
bp = st.number_input("Blood Pressure", min_value=80, max_value=200, value=120)
chol = st.number_input("Cholesterol", min_value=100, max_value=350, value=200)
bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=22.0)
glucose = st.number_input("Glucose Level", min_value=50, max_value=300, value=100)

if st.button("Predict"):
    input_data = np.array([[age, bp, chol, bmi, glucose]])
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ Disease Detected")
    else:
        st.success("✅ No Disease Detected")
