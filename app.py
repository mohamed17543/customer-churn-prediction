import streamlit as st

from model.predict import load_artifact, predict_churn
from model.preprocess import CHOICES

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="centered")
st.title("📉 Telecom Customer Churn Prediction")
st.caption("Enter the customer's details to estimate the probability that they will leave.")

try:
    artifact = load_artifact()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()


def pick(label, key, **kw):
    return st.selectbox(label, CHOICES[key], key=key, **kw)


with st.form("customer"):
    st.subheader("Account")
    c1, c2, c3 = st.columns(3)
    tenure = c1.number_input("Tenure (months)", 0, 72, 12)
    monthly = c2.number_input("Monthly charges", 0.0, 200.0, 70.0, step=0.5)
    total = c3.number_input("Total charges (0 = estimate)", 0.0, 10000.0, 0.0, step=10.0)
    contract = pick("Contract", "Contract")
    payment = pick("Payment method", "PaymentMethod")
    paperless = pick("Paperless billing", "PaperlessBilling")

    st.subheader("Demographics")
    c1, c2 = st.columns(2)
    with c1:
        gender = pick("Gender", "gender")
        senior = pick("Senior citizen", "SeniorCitizen", index=1)
    with c2:
        partner = pick("Partner", "Partner", index=1)
        dependents = pick("Dependents", "Dependents", index=1)

    st.subheader("Services")
    c1, c2 = st.columns(2)
    with c1:
        phone = pick("Phone service", "PhoneService", index=0)
        multi = pick("Multiple lines", "MultipleLines")
        internet = pick("Internet service", "InternetService", index=1)
        security = pick("Online security", "OnlineSecurity", index=1)
        backup = pick("Online backup", "OnlineBackup", index=1)
    with c2:
        device = pick("Device protection", "DeviceProtection", index=1)
        tech = pick("Tech support", "TechSupport", index=1)
        tv = pick("Streaming TV", "StreamingTV", index=1)
        movies = pick("Streaming movies", "StreamingMovies", index=1)
    st.caption("If phone or internet service is 'No', the related add-ons are set automatically.")

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    inputs = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multi, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": device,
        "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": total if total > 0 else None,
    }
    try:
        res = predict_churn(inputs)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Churn probability", f"{res['probability']:.1%}")
    m2.metric("Risk level", res["risk"])
    st.progress(min(res["probability"], 1.0))
    if res["will_churn"]:
        st.error("⚠️ This customer is likely to churn. Consider a retention offer.")
    else:
        st.success("✅ This customer is likely to stay.")
    st.caption(f"Model: {res['model_name']} · decision threshold: {res['threshold']:.2f}")
