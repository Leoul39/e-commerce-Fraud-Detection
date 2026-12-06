"""
app.py
------
Streamlit portfolio app for E-Commerce & Credit-Card Fraud Detection.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.inference import (
    load_artifact,
    predict_credit_transaction,
    predict_fraud_transaction,
)
from scripts.utils import build_ip_lookup_table

st.set_page_config(
    page_title="Fraud Detection — E-Commerce & Credit Card",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def _load_models():
    fraud_art = load_artifact(os.path.join(_REPO_ROOT, "models", "fraud_data_pipeline.joblib"))
    credit_art = load_artifact(os.path.join(_REPO_ROOT, "models", "creditdata_pipeline.joblib"))
    return fraud_art, credit_art


@st.cache_resource
def _load_optional_ip_lookup():
    ip_path = os.path.join(_REPO_ROOT, "data", "IpAddress_to_Country.csv")
    if os.path.exists(ip_path):
        return build_ip_lookup_table(pd.read_csv(ip_path))
    return None


def _extract_countries(feature_columns: list[str]) -> list[str]:
    countries = sorted(c.replace("country_", "", 1) for c in feature_columns if c.startswith("country_"))
    if "United States" in countries:
        countries.remove("United States")
        countries.insert(0, "United States")
    return countries or ["United States", "Other"]


def main() -> None:
    st.title("🛡️ Fraud Detection — E-Commerce & Credit-Card Transactions")
    st.caption(
        "Leakage-free XGBoost pipelines with O(log n) IP-to-country geolocation, "
        "device velocity features, and OOF-tuned decision thresholds."
    )

    try:
        fraud_art, credit_art = _load_models()
    except FileNotFoundError as exc:
        st.error(
            f"Model artifact missing: {exc}\n\n"
            "Run `python scripts/inference.py --train --dataset fraud_data` and "
            "`python scripts/inference.py --train --dataset creditdata` first."
        )
        return

    ip_lookup = _load_optional_ip_lookup()
    countries = _extract_countries(fraud_art["feature_columns"])

    tab1, tab2, tab3 = st.tabs([
        "🛒 E-Commerce Fraud Scorer",
        "💳 Credit Card Scorer",
        "📊 Model Benchmarks & Plots",
    ])

    # ------------------------------------------------------------------
    # Tab 1: E-Commerce Fraud Scorer
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Score an E-Commerce Transaction")

        preset = st.radio(
            "Quick Preset",
            ["Custom / Manual", "Suspicious (1s after signup, 4x device velocity)", "Legitimate (30d account, 1x velocity)"],
            horizontal=True,
        )

        default_gap_sec = 1 if "Suspicious" in preset else (30 * 86400 if "Legitimate" in preset else 3600)
        default_freq = 4 if "Suspicious" in preset else 1
        default_pv = 65.0 if "Suspicious" in preset else 35.0

        with st.form("fraud_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                purchase_value = st.number_input("Purchase Value ($)", min_value=1.0, max_value=5000.0, value=default_pv, step=5.0)
                age = st.number_input("Customer Age", min_value=18, max_value=100, value=29)
                sex = st.selectbox("Sex", ["M", "F"])
            with col2:
                source = st.selectbox("Traffic Source", ["SEO", "Ads", "Direct"])
                browser = st.selectbox("Browser", ["Chrome", "FireFox", "IE", "Opera", "Safari"])
                tx_freq = st.slider("Device Transaction Frequency", min_value=1, max_value=15, value=default_freq)
            with col3:
                gap_sec = st.number_input(
                    "Seconds Between Signup & Purchase",
                    min_value=0,
                    max_value=10_000_000,
                    value=default_gap_sec,
                    step=60,
                )
                ip_input = st.text_input(
                    "IP Address (optional — used if IpAddress_to_Country.csv is present)",
                    value="732758368" if ip_lookup is not None else "",
                )
                country_choice = st.selectbox("Country (fallback if no IP lookup)", countries)

            threshold_override = st.slider(
                "Decision Threshold (OOF-tuned default = {:.2f})".format(fraud_art["threshold"]),
                min_value=0.05,
                max_value=0.95,
                value=float(fraud_art["threshold"]),
                step=0.01,
            )
            submitted = st.form_submit_button("Score Transaction", type="primary")

        if submitted:
            signup_dt = datetime(2015, 5, 1, 12, 0, 0)
            purchase_dt = signup_dt + timedelta(seconds=int(gap_sec))
            tx = {
                "purchase_value": purchase_value,
                "age": age,
                "source": source,
                "browser": browser,
                "sex": sex,
                "ip_address": ip_input.strip() or None,
                "country": None if (ip_lookup is not None and ip_input.strip()) else country_choice,
                "signup_time": signup_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "purchase_time": purchase_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "transaction_frequency": tx_freq,
            }
            res = predict_fraud_transaction(tx, fraud_art, ip_lookup=ip_lookup)
            flagged = res["fraud_probability"] >= threshold_override

            m1, m2, m3 = st.columns(3)
            m1.metric("Fraud Probability", f"{res['fraud_probability'] * 100:.2f}%")
            m2.metric("Decision", "🚨 FLAGGED (FRAUD)" if flagged else "✅ APPROVED (LEGIT)")
            m3.metric("Resolved Country", res["country"])

            if res["risk_signals"]:
                st.warning("**Key Risk Signals:** " + " • ".join(res["risk_signals"]))
            else:
                st.success("No high-risk behavioral rules triggered.")

    # ------------------------------------------------------------------
    # Tab 2: Credit Card Scorer
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Score a Credit-Card Transaction (PCA Features)")
        cc_preset = st.radio(
            "Credit-Card Preset",
            ["Legitimate Baseline (all V=0)", "High-Risk Anomaly (V14=-8, V17=-6, V12=-5)"],
            horizontal=True,
        )
        is_anom = "Anomaly" in cc_preset

        with st.form("credit_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                amount = st.number_input("Amount ($)", min_value=0.0, max_value=25000.0, value=120.0 if is_anom else 25.0)
                time_sec = st.number_input("Time (seconds since start)", min_value=0.0, value=50000.0)
            with c2:
                v14 = st.slider("V14", -15.0, 10.0, -8.0 if is_anom else 0.0, 0.5)
                v17 = st.slider("V17", -15.0, 10.0, -6.0 if is_anom else 0.0, 0.5)
            with c3:
                v12 = st.slider("V12", -15.0, 10.0, -5.0 if is_anom else 0.0, 0.5)
                v10 = st.slider("V10", -15.0, 10.0, -4.0 if is_anom else 0.0, 0.5)

            cc_submitted = st.form_submit_button("Score Credit Transaction", type="primary")

        if cc_submitted:
            cc_tx = {"Time": time_sec, "Amount": amount, "V14": v14, "V17": v17, "V12": v12, "V10": v10}
            cc_res = predict_credit_transaction(cc_tx, credit_art)
            c_m1, c_m2 = st.columns(2)
            c_m1.metric("Fraud Probability", f"{cc_res['fraud_probability'] * 100:.2f}%")
            c_m2.metric("Decision (Threshold={:.2f})".format(cc_res["threshold"]), "🚨 FLAGGED" if cc_res["is_fraud"] else "✅ APPROVED")

    # ------------------------------------------------------------------
    # Tab 3: Benchmarks & Diagnostics
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Leakage-Free Model Evaluation Summary")

        col_a, col_b = st.columns(2)
        for col, title, art in [
            (col_a, "E-Commerce (`fraud_data`)", fraud_art),
            (col_b, "Credit Card (`creditdata`)", credit_art),
        ]:
            with col:
                m = art["metrics"]
                st.markdown(f"#### {title} — **{art['model_name']}**")
                st.json({
                    "test_pr_auc": m.get("pr_auc"),
                    "test_roc_auc": m.get("roc_auc"),
                    "tuned_threshold": m.get("tuned_threshold"),
                    "tuned_precision": m.get("tuned_precision"),
                    "tuned_recall": m.get("tuned_recall"),
                    "tuned_f1": m.get("tuned_f1"),
                })

        st.markdown("---")
        for ds in ("fraud_data", "creditdata"):
            fig_dir = os.path.join(_REPO_ROOT, "reports", "figures", ds)
            if os.path.isdir(fig_dir):
                st.markdown(f"### Diagnostic Plots — `{ds}`")
                for fname in ("pr_roc_curves.png", "confusion_matrices.png", "train_vs_test_pr_auc.png", "threshold_tuning.png", "feature_importance.png"):
                    fpath = os.path.join(fig_dir, fname)
                    if os.path.exists(fpath):
                        st.image(fpath, caption=f"{ds} — {fname}", use_container_width=True)


if __name__ == "__main__":
    main()
