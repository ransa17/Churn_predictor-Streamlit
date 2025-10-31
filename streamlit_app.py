import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow import keras
from scipy.sparse import issparse
import os

MODEL_PATH = 'churn_model_kaggle.h5'
PREPROCESSOR_PATH = 'churn_preprocessor_pipeline_kaggle.joblib'

@st.cache_resource
def load_artifacts():
    """Loads the Keras Model and Scikit-learn Preprocessor Pipeline."""
    try:
        model = keras.models.load_model(MODEL_PATH)
        
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        
        feature_list = [
            'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 
            'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 
            'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 
            'MonthlyCharges', 'TotalCharges'
        ]
        
        return model, preprocessor, feature_list
    except Exception as e:
        st.error(f"Error loading model artifacts. Please ensure '{MODEL_PATH}' and '{PREPROCESSOR_PATH}' exist. Error: {e}")
        return None, None, None

model, preprocessor, feature_cols = load_artifacts()

def make_prediction(input_data: pd.DataFrame):
    """Processes input data and returns the churn prediction probability."""
    if preprocessor is None or model is None:
        return 0.0, "Model Not Loaded"

    try:
        X_processed = preprocessor.transform(input_data)

        if issparse(X_processed):
            X_processed = X_processed.toarray()
        
        churn_proba = model.predict(X_processed)[0][0]
        
        return float(churn_proba), "SUCCESS"
    except Exception as e:
        return 0.0, f"Prediction Error: {e}"

st.set_page_config(page_title="Churn Predictor", layout="wide")
st.title("Telco Customer Churn Predictor 📞💔")
st.markdown("Enter the customer details below to forecast their probability of churning.")

if model is None or preprocessor is None:
    st.warning("Prediction service is offline. Please check model files.")
else:
    with st.form("churn_form"):
        st.subheader("Customer Profile & Contract Details")
        col1, col2, col3 = st.columns(3)

        gender = col1.selectbox("Gender", ["Male", "Female"])
        senior_citizen = col1.radio("Senior Citizen?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = col1.radio("Has Partner?", ["Yes", "No"])
        dependents = col1.radio("Has Dependents?", ["Yes", "No"])
        
        tenure = col2.slider("Tenure (Months)", 0, 72, 24)
        phone_service = col2.radio("Phone Service?", ["Yes", "No"])
        multiple_lines = col2.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
        internet_service = col2.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        
        contract = col3.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = col3.radio("Paperless Billing?", ["Yes", "No"])
        payment_method = col3.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly_charges = col3.number_input("Monthly Charges ($)", min_value=10.0, max_value=200.0, value=70.0, step=0.1)
        total_charges = col3.number_input("Total Charges ($)", min_value=0.0, max_value=9000.0, value=1500.0, step=0.1)


        st.subheader("Value-Added Services")
        col4, col5, col6, col7 = st.columns(4)
        
        online_security = col4.selectbox("Online Security", ["No internet service", "No", "Yes"])
        online_backup = col5.selectbox("Online Backup", ["No internet service", "No", "Yes"])
        device_protection = col6.selectbox("Device Protection", ["No internet service", "No", "Yes"])
        tech_support = col7.selectbox("Tech Support", ["No internet service", "No", "Yes"])
        streaming_tv = col4.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
        streaming_movies = col5.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
        
        st.markdown("---")
        submitted = st.form_submit_button("Predict Churn Probability")

    if submitted:
       
        raw_data = {
            'gender': gender,
            'SeniorCitizen': senior_citizen,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': phone_service,
            'MultipleLines': multiple_lines,
            'InternetService': internet_service,
            'OnlineSecurity': online_security,
            'OnlineBackup': online_backup,
            'DeviceProtection': device_protection,
            'TechSupport': tech_support,
            'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies,
            'Contract': contract,
            'PaperlessBilling': paperless_billing,
            'PaymentMethod': payment_method,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges
        }
        
        
        input_df = pd.DataFrame([raw_data], columns=feature_cols)

        probability, status = make_prediction(input_df)

        if status == "SUCCESS":
            probability_percent = probability * 100
            
            if probability >= 0.7:
                st.error(f"High Risk of Churn ({probability_percent:.2f}%) 🚨")
                st.balloons()
                st.markdown("### Recommendation: Immediate outreach required. Offer retention deals or advanced technical support.")
            elif probability >= 0.4:
                st.warning(f"Moderate Risk of Churn ({probability_percent:.2f}%) ⚠️")
                st.markdown("### Recommendation: Target with personalized marketing or service check-up offers.")
            else:
                st.success(f"Low Risk of Churn ({probability_percent:.2f}%) ✅")
                st.markdown("### Recommendation: Continue standard service and look for upsell opportunities.")
                
            st.metric(label="Predicted Churn Probability", value=f"{probability_percent:.2f}%")
        else:
            st.error(f"Prediction failed. Reason: {status}")
