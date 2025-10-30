import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title='SmartPremium', layout='centered')

st.title('SmartPremium - Insurance Premium Predictor')

st.sidebar.header('Model')
model_path = st.sidebar.text_input('Path to model', 'models/smartpremium_model.joblib')

# Example inputs (add / modify fields to match your dataset)
age = st.number_input('Age', min_value=18, max_value=100, value=35)
gender = st.selectbox('Gender', ['Male','Female'])
income = st.number_input('Annual Income', min_value=0.0, value=50000.0, step=1000.0)
health_score = st.number_input('Health Score', min_value=0.0, max_value=100.0, value=70.0)
prev_claims = st.number_input('Previous Claims', min_value=0, value=0)
vehicle_age = st.number_input('Vehicle Age', min_value=0, value=3)
credit_score = st.number_input('Credit Score', min_value=0, max_value=1000, value=650)
duration = st.number_input('Insurance Duration (years)', min_value=1, value=1)

if st.button('Predict'):
    try:
        model = joblib.load(model_path)
        row = {
            'Age': age,
            'Gender': gender,
            'Annual Income': income,
            'Health Score': health_score,
            'Previous Claims': prev_claims,
            'Vehicle Age': vehicle_age,
            'Credit Score': credit_score,
            'Insurance Duration': duration
        }
        df = pd.DataFrame([row])
        pred = model.predict(df)[0]
        st.success(f'Predicted premium: {pred:,.2f}')
    except Exception as e:
        st.error('Error loading model or predicting. Check model path and input fields.')
        st.exception(e)
