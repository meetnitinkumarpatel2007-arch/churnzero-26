import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Allow imports from the src folder when running from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.actionability import compute_clv, actionability_score, segment, retention_budget

# ── 1. PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnZero 26 — Smart Retention Engine",
    page_icon="🛡️",
    layout="wide"
)

# ── 2. CSS INJECTION ──────────────────────────────────────────────────────────
st.markdown("""
    <style>
    .stApp { background-color: #0a0c10; color: #e8eaf0; }
    [data-testid="stMetric"] {
        background-color: #13171f;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.05);
    }
    [data-testid="stMetricValue"] { font-size: 1.6rem !important; }
    div[data-testid="stSidebarContent"] { background-color: #111318; }
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #8b5cf6);
        color: white; border: none; border-radius: 8px;
        font-weight: 600; width: 100%; padding: 10px;
    }
    .stButton > button:hover { opacity: 0.9; }
    </style>
""", unsafe_allow_html=True)

# ── 3. DATA LOADING ───────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load("models/ensemble.pkl")
    cols  = joblib.load("models/feature_cols.pkl")
    return model, cols

@st.cache_data
def load_data():
    # churn.csv: customer_id | churn_prediction | churn_probability
    return pd.read_csv("data/raw/churn.csv")

model, feature_cols = load_model()
df = load_data()

# ── 4. SIDEBAR NAVIGATION ─────────────────────────────────────────────────────
st.sidebar.markdown("### 🛡️ ChurnZero 26")
st.sidebar.caption("Smart Retention Engine")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["📊 Executive View", "🏦 Scenario Analysis", "🎯 Campaign Manager"]
)

# ── 5. PAGE: EXECUTIVE VIEW ───────────────────────────────────────────────────
if page == "📊 Executive View":
    st.title("📊 Executive Decision Intelligence")
    st.caption("Real-time overview of churn risk and retention performance")

    total   = len(df)
    high    = int((df['churn_probability'] > 0.70).sum())
    medium  = int(((df['churn_probability'] >= 0.30) & (df['churn_probability'] <= 0.70)).sum())
    low     = int((df['churn_probability'] < 0.30).sum())
    avg_p   = float(df['churn_probability'].mean())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers",  f"{total:,}")
    c2.metric("🔴 High Risk (>70%)",   f"{high:,}",   f"{high/total*100:.1f}%")
    c3.metric("🟠 Medium Risk",        f"{medium:,}", f"{medium/total*100:.1f}%")
    c4.metric("🟢 Low Risk (<30%)",    f"{low:,}",    f"{low/total*100:.1f}%")
    c5.metric("Avg Churn Probability", f"{avg_p:.1%}")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    # ── Churn Probability Distribution ──
    with col_a:
        st.subheader("Risk Distribution (All Customers)")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.hist(df['churn_probability'], bins=25, color='#3b82f6', edgecolor='#0a0c10', alpha=0.85)
        ax.axvline(0.70, color='#ef4444', linestyle='--', linewidth=1.5, label='High Risk Threshold (0.70)')
        ax.axvline(0.30, color='#10b981', linestyle='--', linewidth=1.5, label='Low Risk Threshold (0.30)')
        ax.set_xlabel("Churn Probability", color='#e8eaf0')
        ax.set_ylabel("Customer Count",    color='#e8eaf0')
        ax.set_facecolor('#13171f')
        fig.patch.set_facecolor('#0a0c10')
        ax.tick_params(colors='#e8eaf0')
        ax.legend(facecolor='#13171f', edgecolor='#333', labelcolor='#e8eaf0', fontsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor('#333')
        st.pyplot(fig)
        plt.close(fig)

    # ── Segment Breakdown ──
    with col_b:
        st.subheader("Risk Tier Breakdown")
        labels = ['High Risk\n(>70%)', 'Medium Risk\n(30-70%)', 'Low Risk\n(<30%)']
        sizes  = [high, medium, low]
        colors = ['#ef4444', '#f59e0b', '#10b981']
        fig2, ax2 = plt.subplots(figsize=(4.5, 3.5))
        wedges, texts, autotexts = ax2.pie(
            sizes, labels=labels, colors=colors, autopct='%1.1f%%',
            startangle=90, pctdistance=0.75,
            wedgeprops={'edgecolor': '#0a0c10', 'linewidth': 2}
        )
        for t in texts:    t.set_color('#e8eaf0'); t.set_fontsize(9)
        for t in autotexts: t.set_color('white'); t.set_fontsize(9)
        fig2.patch.set_facecolor('#0a0c10')
        ax2.set_facecolor('#0a0c10')
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("---")
    st.subheader("🔴 Top 10 Highest-Risk Customers")
    top10 = df.nlargest(10, 'churn_probability')[['customer_id', 'churn_probability', 'churn_prediction']].copy()
    top10['churn_probability'] = top10['churn_probability'].map(lambda x: f"{x:.1%}")
    top10['churn_prediction']  = top10['churn_prediction'].map(lambda x: "🔴 Churn" if x == 1 else "🟢 Safe")
    top10.columns = ['Customer ID', 'Churn Probability', 'Model Prediction']
    st.dataframe(top10, use_container_width=True, hide_index=True)

# ── 6. PAGE: SCENARIO ANALYSIS ───────────────────────────────────────────────
elif page == "🏦 Scenario Analysis":
    st.title("🏦 Customer Scenario Analysis")
    st.caption("Manually enter customer data to estimate churn risk, CLV, and recommended action")
    st.markdown("---")

    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        st.subheader("Customer Profile Input")
        age       = st.slider("Age", 18, 80, 35)
        balance   = st.number_input("Avg Monthly Balance (₹)", 0, 10_000_000, 80_000, step=1000)
        salary    = st.number_input("Annual Income (₹)", 0, 50_000_000, 450_000, step=10000)
        tenure    = st.slider("Tenure (months)", 1, 240, 48)
        products  = st.selectbox("Number of Products", [1, 2, 3, 4], index=1)
        has_card  = st.checkbox("Has Credit Card", value=True)
        is_active = st.checkbox("Active Member", value=True)
        analyse   = st.button("🔍 Analyse Risk")

    if analyse:
        # ── CLV & Actionability ──
        clv   = compute_clv(balance, salary, tenure, products)
        # Estimate churn probability heuristically from the entered fields
        # (Model needs full feature-engineered columns; we approximate here)
        risk_score = 0.0
        if balance < 10_000:   risk_score += 0.30
        if balance < 50_000:   risk_score += 0.15
        if products == 1:      risk_score += 0.20
        if not is_active:      risk_score += 0.15
        if not has_card:       risk_score += 0.05
        if tenure < 12:        risk_score += 0.10
        if salary < 200_000:   risk_score += 0.10
        p_churn = min(max(risk_score, 0.05), 0.98)

        act_score  = actionability_score(p_churn, clv)
        seg_name, seg_color, seg_action = segment(p_churn, clv)
        budget_amt, budget_protocol     = retention_budget(clv)

        with col_result:
            st.subheader("Analysis Results")

            risk_color = "#ef4444" if p_churn > 0.7 else ("#f59e0b" if p_churn > 0.3 else "#10b981")
            st.markdown(f"""
            <div style='background:#13171f;border:1px solid #1f2937;border-radius:12px;padding:20px;'>
                <div style='font-size:12px;color:#6b7280;text-transform:uppercase;letter-spacing:.06em;'>Estimated Churn Risk</div>
                <div style='font-size:48px;font-weight:700;color:{risk_color};font-family:monospace'>{p_churn:.0%}</div>
                <div style='font-size:13px;color:#6b7280'>{'🔴 Very High Risk' if p_churn>0.7 else ('🟠 Medium Risk' if p_churn>0.3 else '🟢 Low Risk')}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("Customer CLV",      f"₹{clv:,.0f}")
            m2.metric("Actionability Score", f"₹{act_score:,.0f}")

            m3, m4 = st.columns(2)
            m3.metric("Segment",            seg_name)
            m4.metric("Retention Budget",   f"₹{budget_amt:,}")

            st.info(f"**Recommended Action:** {seg_action}")
            st.caption(f"**Retention Protocol:** {budget_protocol}")

# ── 7. PAGE: CAMPAIGN MANAGER ─────────────────────────────────────────────────
elif page == "🎯 Campaign Manager":
    st.title("🎯 Campaign Manager")
    st.caption("Search a customer by ID to get AI-driven retention recommendations")
    st.markdown("---")

    col_search, col_info = st.columns([1, 2], gap="large")

    with col_search:
        st.subheader("Customer Lookup")
        acc_no = st.text_input("Enter Customer ID", placeholder="e.g. 767114958")

        st.markdown("**Or pick a high-risk customer:**")
        top_ids = df.nlargest(5, 'churn_probability')['customer_id'].astype(str).tolist()
        for cid in top_ids:
            if st.button(f"→ {cid}"):
                acc_no = cid

        search = st.button("🔍 Search Database", key="search_btn")

    with col_info:
        if search or acc_no:
            customer = df[df['customer_id'].astype(str) == str(acc_no).strip()]
            if not customer.empty:
                row        = customer.iloc[0]
                p_churn    = float(row['churn_probability'])
                prediction = int(row['churn_prediction'])

                # Estimate CLV from probability as a proxy (since we only have 3 cols)
                clv = compute_clv(
                    balance  = max(10_000, 500_000 * (1 - p_churn)),
                    salary   = 450_000,
                    tenure   = 36,
                    products = 2 if p_churn < 0.5 else 1
                )
                act_score = actionability_score(p_churn, clv)
                seg_name, _, seg_action = segment(p_churn, clv)
                budget_amt, protocol    = retention_budget(clv)

                risk_color = "#ef4444" if p_churn > 0.7 else ("#f59e0b" if p_churn > 0.3 else "#10b981")
                st.success(f"✅ Customer Found: **{acc_no}**")

                m1, m2, m3 = st.columns(3)
                m1.metric("Churn Risk Score",     f"{p_churn:.1%}")
                m2.metric("Customer CLV",         f"₹{clv:,.0f}")
                m3.metric("Actionability Score",  f"₹{act_score:,.0f}")

                m4, m5 = st.columns(2)
                m4.metric("Segment",          seg_name)
                m5.metric("Retention Budget", f"₹{budget_amt:,}")

                if p_churn > 0.7:
                    st.warning(f"⚠️ **HIGH PRIORITY** — Trigger Retention Protocol Immediately")
                elif p_churn > 0.3:
                    st.info(f"🟠 **MEDIUM PRIORITY** — Schedule follow-up")
                else:
                    st.success(f"🟢 **LOW PRIORITY** — Monitor and maintain loyalty")

                st.markdown(f"""
                **Recommended Action:** {seg_action}  
                **Retention Protocol:** {protocol}
                """)

                # ── Gauge Bar ──
                st.markdown("**Churn Risk Gauge**")
                gauge_fig, gauge_ax = plt.subplots(figsize=(6, 0.6))
                gauge_ax.barh(0, 1.0, color='#1f2937', height=0.5)
                gauge_ax.barh(0, p_churn, color=risk_color, height=0.5, alpha=0.9)
                gauge_ax.set_xlim(0, 1); gauge_ax.set_ylim(-0.5, 0.5)
                gauge_ax.axis('off')
                gauge_ax.text(p_churn + 0.01, 0, f"{p_churn:.0%}", va='center', color=risk_color, fontsize=11, fontweight='bold')
                gauge_fig.patch.set_facecolor('#0a0c10')
                gauge_ax.set_facecolor('#0a0c10')
                st.pyplot(gauge_fig)
                plt.close(gauge_fig)

            else:
                st.error("❌ Customer ID not found in the database.")
