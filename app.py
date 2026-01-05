# app.py  (UPGRADED UI + FIXED PIPELINE)

import streamlit as st
import numpy as np
import pandas as pd
import joblib


# ================= LOAD MODEL & ENCODER =================
model = joblib.load("fraud_model_smote.pkl")
type_encoder = joblib.load("type_encoder.pkl")

FEATURE_COLUMNS = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]


# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="centered"
)


# ================= CUSTOM STYLING =================
st.markdown("""
<style>
body {
    background: radial-gradient(circle at top left, #1e293b, #020617);
}
.main {
    background-color: transparent;
}
.title {
    text-align: center;
    font-size: 38px;
    font-weight: 800;
    color: #f9fafb;
    margin-bottom: 5px;
}
.subtext {
    text-align: center;
    color: #9ca3af;
    font-size: 16px;
    margin-bottom: 30px;
}
.input-card {
    background: rgba(15,23,42,0.9);
    border-radius: 18px;
    padding: 24px 22px 18px 22px;
    box-shadow: 0 18px 40px rgba(0,0,0,0.55);
    border: 1px solid rgba(148,163,184,0.35);
}
.result-safe {
    background: linear-gradient(135deg, #166534, #22c55e);
    padding: 18px;
    border-radius: 18px;
    color: #ecfdf5;
    font-weight: 800;
    font-size: 22px;
    text-align: center;
}
.result-fraud {
    background: linear-gradient(135deg, #b91c1c, #f97316);
    padding: 18px;
    border-radius: 18px;
    color: #fef2f2;
    font-weight: 800;
    font-size: 22px;
    text-align: center;
}
.info-text {
    color: #9ca3af;
    font-size: 13px;
}
button[kind="primary"] {
    border-radius: 999px !important;
}
</style>
""", unsafe_allow_html=True)


# ================= HEADER =================
st.markdown('<div class="title">🛡️ Fraud Detection System</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtext">AI-powered prediction of whether a bank transaction is <b>Fraudulent</b> or <b>Safe</b></p>',
    unsafe_allow_html=True
)

st.write("")


# ================= INPUT SECTION =================
st.markdown("### 💳 Enter Transaction Details")

with st.container():
    st.markdown('<div class="input-card">', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        tx_type = st.selectbox(
            "Transaction Type",
            sorted(type_encoder.classes_.tolist())
        )
        amount = st.number_input("Transaction Amount (₹)", min_value=0.0, step=50.0, format="%.2f")
        oldbalanceOrg = st.number_input("Sender Old Balance (₹)", min_value=0.0, format="%.2f")

    with col2:
        newbalanceOrig = st.number_input("Sender New Balance (₹)", min_value=0.0, format="%.2f")
        oldbalanceDest = st.number_input("Receiver Old Balance (₹)", min_value=0.0, format="%.2f")
        newbalanceDest = st.number_input("Receiver New Balance (₹)", min_value=0.0, format="%.2f")

    st.markdown("</div>", unsafe_allow_html=True)

st.write("")


# ================= PREDICTION =================
if st.button("🔍 Check Transaction", use_container_width=True):

    tx_type_encoded = type_encoder.transform([tx_type])[0]

    input_df = pd.DataFrame([{
        "type": tx_type_encoded,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest
    }])[FEATURE_COLUMNS]

    fraud_prob = model.predict_proba(input_df)[0][1]
    pred = int(fraud_prob >= 0.5)

    st.write("---")

    colA, colB = st.columns([2, 1])

    with colA:
        if pred == 1:
            st.markdown('<div class="result-fraud">🚨 Fraud Detected</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-safe">✅ Transaction is Safe</div>', unsafe_allow_html=True)

        st.write("")
        st.markdown(
            f"<span class='info-text'>Fraud probability: <b>{fraud_prob:.2%}</b> &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"Safe probability: <b>{1 - fraud_prob:.2%}</b></span>",
            unsafe_allow_html=True
        )

    with colB:
        st.write("Risk Gauge")
        st.progress(float(fraud_prob))

        if fraud_prob >= 0.75:
            st.caption("High risk – block or manually review.")
        elif fraud_prob >= 0.40:
            st.caption("Medium risk – flag for additional checks.")
        else:
            st.caption("Low risk – can be auto-approved.")


st.write("---")
st.markdown(
    "<center class='info-text'>Built by Farhan with ❤️ and machine learning</center>",
    unsafe_allow_html=True,
)
