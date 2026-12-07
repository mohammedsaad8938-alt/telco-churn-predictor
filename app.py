import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Telco Churn Predictor", layout="centered")
st.title("Telecom Customer Churn Risk Predictor")
st.write("Adjust customer profile & billing details below to estimate churn probability.")

@st.cache_resource
def load_trained_model():
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    df = pd.read_csv(url)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop(columns=["customerID"])

    service_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    df["NumServices"] = (df[service_cols] == "Yes").sum(axis=1)
    df["ChargeRatio"] = df["MonthlyCharges"] / (df["TotalCharges"] + 1)

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"Yes": 1, "No": 0})

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X.select_dtypes(include=["object"]).columns

    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    pipe = Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced"))
    ])
    pipe.fit(X, y)
    return pipe

model = load_trained_model()

col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

with col2:
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    tech_supp = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

total_charges = tenure * monthly_charges
num_services = sum(x == "Yes" for x in [online_sec, tech_supp])
charge_ratio = monthly_charges / (total_charges + 1)

input_df = pd.DataFrame([{
    "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": internet, "OnlineSecurity": online_sec,
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": tech_supp,
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": contract,
    "PaperlessBilling": paperless, "PaymentMethod": payment,
    "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
    "NumServices": num_services, "ChargeRatio": charge_ratio
}])

if st.button("Predict Churn Risk", type="primary"):
    prob = model.predict_proba(input_df)[0][1]
    st.metric("Predicted Churn Probability", f"{prob * 100:.1f}%")
    if prob >= 0.5:
        st.error("High Churn Risk — Recommend retention offer or long-term contract discount.")
    else:
        st.success("Low Churn Risk — Customer likely to stay.")
