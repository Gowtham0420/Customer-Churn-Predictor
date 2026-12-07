import pandas as pd
import joblib
import streamlit as st

st.title("Customer Churn Predictor")
st.write("Enter a customer's details to estimate the chance they will leave.")
# load the trained model and the column from joblib
model = joblib.load("model/churn_model.joblib")
columns = joblib.load("model/columns.joblib")

# give the selectbox and number_input as widgets for the user information.
gender = st.selectbox("Gender", ["Female", "Male"])
tenure = st.slider("Tenure(months)", 0, 72, 12)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
monthly = st.number_input("Monthly charges", 18.0, 120.0, 70.0)
SeniorCitizen = st.selectbox("SeniorCitizen", ["No", "Yes"])
Partner = st.selectbox("Partner", ["No", "Yes"])
Dependents = st.selectbox("Dependents", ["No", "Yes"])
PaperlessBilling = st.selectbox("PaperlessBiling", ["No", "Yes"])
PhoneService = st.selectbox("PhoneService", ["No", "Yes"])
MultipleLines = st.selectbox(
    "MultipleLines", ["No", "Yes", "No phone service"])
InternetService = st.selectbox("InternetService", ["DSL", "Fiber optic", "No"])
OnllineSecurity = st.selectbox(
    "OnllineSecurity", ["No", "Yes", "No internet service"])
OnlineBackup = st.selectbox(
    "OnllineBackup", ["No", "Yes", "No internet service"])
DeviceProtection = st.selectbox(
    "DeviceProtection", ["No", "Yes", "No internet service"])
TechSupport = st.selectbox("TechSupport", ["No", "Yes", "No internet service"])
StreamingTv = st.selectbox("StreamingTV", ["No", "Yes", "No internet service"])
StreamingMovies = st.selectbox(
    "StreamingMovies", ["No", "Yes", "No internet service"])
PaymentMethod = st.selectbox("PaymentMethod", [
                             "Electronic check", "Mailed check", "Bank transer(automatic)", "Credit card(automatic)"])
# making customer dictionary.
if st.button("Predict"):
    customer = {
        "gender": gender,
        "SeniorCitizen": 1 if SeniorCitizen == "Yes" else 0,  # type: ignore
        "tenure": tenure,
        "Contract": contract,
        "MonthlyCharges": monthly,
        "TotalCharges": monthly*tenure,
        "Partner": Partner,
        "Dependents": Dependents,
        "PaperlessBilling": PaperlessBilling,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnllineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTv,
        "StreamingMovies": StreamingMovies,
        "PaymentMethod": PaymentMethod
    }
    new_df = pd.DataFrame([customer])# making the dictionary as model input
    new_df = pd.get_dummies(new_df)
    new_df = new_df.reindex(columns=columns, fill_value=0)
    prob=model.predict_proba(new_df)[0][1]
    st.metric("Churn probability", f"{prob:.0%}")
    st.progress(float(prob))
    if prob>0.5:
        st.error("High risk: this customer is likely to leave.")
    else:
        st.success("Low risk: this customer is likely to stay.")