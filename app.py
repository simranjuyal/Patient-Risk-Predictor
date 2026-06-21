"""
🏥 AI Patient Risk Predictor — Streamlit Application

A beautiful, interactive dashboard for predicting patient health risk
using a trained machine learning model.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import sys

# ---- Path setup ----
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from utils.preprocessing import preprocess_single_patient

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# ──────────────────────────────────────────────────────────────────────
# Page configuration
# ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Patient Risk Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────
# Custom CSS for premium look
# ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* --- Global --- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* --- Header --- */
    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2.4rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #a8a4ce;
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }

    /* --- Risk cards --- */
    .risk-card {
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 4px 24px rgba(0,0,0,0.15);
        transition: transform 0.2s ease;
    }
    .risk-card:hover {
        transform: translateY(-4px);
    }
    .risk-low {
        background: linear-gradient(135deg, #00b09b, #96c93d);
    }
    .risk-medium {
        background: linear-gradient(135deg, #f7971e, #ffd200);
    }
    .risk-high {
        background: linear-gradient(135deg, #e53935, #e35d5b);
    }
    .risk-card h2 {
        color: white;
        font-size: 2rem;
        margin: 0;
        font-weight: 700;
    }
    .risk-card p {
        color: rgba(255,255,255,0.9);
        font-size: 1rem;
        margin-top: 0.5rem;
    }

    /* --- Metric cards --- */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #7c3aed;
        margin-bottom: 0.8rem;
    }
    .metric-card h4 {
        color: #a78bfa;
        font-size: 0.85rem;
        margin: 0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-card h2 {
        color: #ffffff;
        font-size: 1.6rem;
        margin: 0.3rem 0 0 0;
        font-weight: 600;
    }

    /* --- Sidebar --- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #a78bfa;
    }

    /* --- Info boxes --- */
    .info-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #2d2b55;
        padding: 1.2rem;
        border-radius: 12px;
        margin: 0.5rem 0;
    }
    .info-box h4 {
        color: #7c3aed;
        margin: 0 0 0.5rem 0;
    }
    .info-box p {
        color: #c4b5fd;
        margin: 0;
        font-size: 0.9rem;
        line-height: 1.5;
    }

    /* --- Probability bars --- */
    .prob-bar-container {
        background: #1a1a2e;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .prob-label {
        color: #e0e0e0;
        font-weight: 500;
        margin-bottom: 4px;
    }
    .prob-bar {
        height: 28px;
        border-radius: 14px;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        padding-left: 12px;
        color: white;
        font-weight: 600;
        font-size: 0.85rem;
        transition: width 0.5s ease;
    }

    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    div[data-testid="stDecoration"] {
        background-image: linear-gradient(90deg, #7c3aed, #2563eb);
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────
# Load model artifacts
# ──────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(MODEL_DIR, "risk_model.pkl"))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    metadata = joblib.load(os.path.join(MODEL_DIR, "model_metadata.pkl"))
    return model, label_encoder, metadata


@st.cache_data
def load_dataset():
    return pd.read_csv(os.path.join(DATA_DIR, "patient_data.csv"))


# ──────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🏥 AI Patient Risk Predictor</h1>
    <p>Powered by Machine Learning • Predict patient health risk in real time</p>
</div>
""", unsafe_allow_html=True)

# Check if model exists
model_path = os.path.join(MODEL_DIR, "risk_model.pkl")
if not os.path.exists(model_path):
    st.error("⚠️ **Model not found!** Please run the training pipeline first:")
    st.code("python data/generate_data.py\npython models/train_model.py", language="bash")
    st.stop()

model, label_encoder, metadata = load_model()
df_full = load_dataset()

# ──────────────────────────────────────────────────────────────────────
# Sidebar — Patient Input Form
# ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🩺 Patient Information")
    st.markdown("---")

    st.markdown("### 👤 Demographics")
    age = st.slider("Age", 18, 90, 45, help="Patient's age in years")
    gender = st.selectbox("Gender", ["Male", "Female"])

    st.markdown("---")
    st.markdown("### 💓 Vitals")
    systolic_bp = st.slider("Systolic Blood Pressure (mmHg)", 80, 200, 120,
                             help="Normal: < 120 | Elevated: 120–129 | High: ≥ 130")
    diastolic_bp = st.slider("Diastolic Blood Pressure (mmHg)", 50, 130, 80,
                              help="Normal: < 80 | High: ≥ 80")
    heart_rate = st.slider("Heart Rate (bpm)", 50, 120, 72,
                            help="Normal resting: 60–100 bpm")

    st.markdown("---")
    st.markdown("### 🧪 Metabolic")
    blood_sugar = st.slider("Fasting Blood Sugar (mg/dL)", 60, 300, 100,
                             help="Normal: < 100 | Prediabetic: 100–125 | Diabetic: ≥ 126")
    bmi = st.slider("BMI", 15.0, 50.0, 25.0, step=0.1,
                     help="Underweight: < 18.5 | Normal: 18.5–24.9 | Overweight: 25–29.9 | Obese: ≥ 30")
    cholesterol = st.slider("Cholesterol (mg/dL)", 120, 350, 200,
                             help="Desirable: < 200 | Borderline: 200–239 | High: ≥ 240")

    st.markdown("---")
    st.markdown("### 🏃 Lifestyle")
    smoking = st.selectbox("Smoking", ["No", "Yes"])
    alcohol_intake = st.selectbox("Alcohol Consumption", ["No", "Yes"])
    physical_activity = st.selectbox("Physical Activity Level", ["Low", "Moderate", "High"])

    st.markdown("---")
    st.markdown("### 🧬 Other Factors")
    family_history = st.selectbox("Family History of Heart Disease", ["No", "Yes"])
    sleep_hours = st.slider("Sleep Hours per Night", 3.0, 12.0, 7.0, step=0.5)
    stress_level = st.slider("Stress Level (1–10)", 1, 10, 5)

    predict_btn = st.button("🔍  Predict Risk", use_container_width=True, type="primary")

# ──────────────────────────────────────────────────────────────────────
# Main Content — Tabs
# ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Data Explorer", "🤖 Model Insights"])

# ╭─────────────────────────────────────────────────────╮
# │  TAB 1: Prediction                                  │
# ╰─────────────────────────────────────────────────────╯
with tab1:
    if predict_btn:
        patient_data = {
            "age": age,
            "gender": gender,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "heart_rate": heart_rate,
            "blood_sugar": blood_sugar,
            "bmi": bmi,
            "cholesterol": cholesterol,
            "smoking": 1 if smoking == "Yes" else 0,
            "alcohol_intake": 1 if alcohol_intake == "Yes" else 0,
            "physical_activity": physical_activity,
            "family_history": 1 if family_history == "Yes" else 0,
            "sleep_hours": sleep_hours,
            "stress_level": stress_level,
        }

        X_input = preprocess_single_patient(patient_data)
        prediction = model.predict(X_input)[0]
        probabilities = model.predict_proba(X_input)[0]

        predicted_label = label_encoder.inverse_transform([prediction])[0]

        # ---- Risk card ----
        risk_styles = {
            "Low": ("risk-low", "✅", "Patient shows low health risk indicators."),
            "Medium": ("risk-medium", "⚠️", "Some risk factors detected. Monitoring recommended."),
            "High": ("risk-high", "🚨", "Multiple high-risk factors. Immediate medical review advised."),
        }

        css_class, icon, description = risk_styles.get(predicted_label, risk_styles["Medium"])

        st.markdown(f"""
        <div class="risk-card {css_class}">
            <h2>{icon} {predicted_label} Risk</h2>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ---- Probabilities ----
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("#### 📊 Risk Probability Breakdown")
            prob_colors = {"Low": "#00b09b", "Medium": "#f7971e", "High": "#e53935"}

            fig_prob = go.Figure()
            for i, cls in enumerate(label_encoder.classes_):
                fig_prob.add_trace(go.Bar(
                    x=[probabilities[i] * 100],
                    y=[cls],
                    orientation="h",
                    marker_color=prob_colors.get(cls, "#7c3aed"),
                    text=f"{probabilities[i]*100:.1f}%",
                    textposition="auto",
                    name=cls,
                ))
            fig_prob.update_layout(
                showlegend=False,
                height=200,
                margin=dict(l=0, r=0, t=10, b=0),
                xaxis=dict(range=[0, 100], title="Probability (%)",
                           gridcolor="#2d2b55", color="#a0a0a0"),
                yaxis=dict(color="#e0e0e0"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#e0e0e0"),
            )
            st.plotly_chart(fig_prob, use_container_width=True)

        with col2:
            st.markdown("#### 📋 Patient Summary")
            summary_items = [
                ("Age", f"{age} years"),
                ("BMI", f"{bmi:.1f}"),
                ("BP", f"{systolic_bp}/{diastolic_bp}"),
                ("Sugar", f"{blood_sugar} mg/dL"),
                ("Cholesterol", f"{cholesterol} mg/dL"),
                ("Heart Rate", f"{heart_rate} bpm"),
            ]
            for label, value in summary_items:
                st.markdown(f"""
                <div class="metric-card">
                    <h4>{label}</h4>
                    <h2>{value}</h2>
                </div>
                """, unsafe_allow_html=True)

        # ---- Radar chart ----
        st.markdown("#### 🕸️ Patient Health Profile (Radar Chart)")

        # Normalize values to 0-100 scale for radar
        radar_features = ["Age", "Systolic BP", "Blood Sugar", "BMI", "Cholesterol", "Heart Rate", "Stress"]
        radar_values = [
            (age - 18) / (90 - 18) * 100,
            (systolic_bp - 80) / (200 - 80) * 100,
            (blood_sugar - 60) / (300 - 60) * 100,
            (bmi - 15) / (50 - 15) * 100,
            (cholesterol - 120) / (350 - 120) * 100,
            (heart_rate - 50) / (120 - 50) * 100,
            (stress_level - 1) / 9 * 100,
        ]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=radar_values + [radar_values[0]],
            theta=radar_features + [radar_features[0]],
            fill="toself",
            fillcolor="rgba(124, 58, 237, 0.25)",
            line=dict(color="#7c3aed", width=2),
            marker=dict(size=6, color="#a78bfa"),
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="#2d2b55",
                                color="#a0a0a0", tickfont=dict(size=10)),
                angularaxis=dict(gridcolor="#2d2b55", color="#e0e0e0"),
            ),
            showlegend=False,
            height=420,
            margin=dict(l=60, r=60, t=30, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#e0e0e0"),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # ---- Recommendations ----
        st.markdown("#### 💡 Health Recommendations")
        recommendations = []
        if systolic_bp >= 140 or diastolic_bp >= 90:
            recommendations.append("🔴 **High Blood Pressure** — Reduce sodium intake, increase potassium, exercise regularly, and consult a physician about antihypertensive medication.")
        if blood_sugar >= 126:
            recommendations.append("🔴 **Elevated Blood Sugar** — Monitor glucose levels closely. Consider HbA1c testing. Reduce refined carbohydrates and sugary foods.")
        if bmi >= 30:
            recommendations.append("🟠 **Obesity** — Aim for gradual weight loss (0.5–1 kg/week) through calorie control and increased physical activity.")
        elif bmi >= 25:
            recommendations.append("🟡 **Overweight** — Maintain a balanced diet and aim for 150+ minutes of moderate exercise per week.")
        if cholesterol >= 240:
            recommendations.append("🔴 **High Cholesterol** — Reduce saturated fat. Increase fiber intake. Consider statin therapy after physician consultation.")
        if smoking == "Yes":
            recommendations.append("🔴 **Smoking** — Quitting smoking is the single most impactful change. Seek support through cessation programs.")
        if sleep_hours < 6:
            recommendations.append("🟡 **Insufficient Sleep** — Aim for 7–9 hours. Maintain a consistent sleep schedule and limit screen time before bed.")
        if stress_level >= 7:
            recommendations.append("🟠 **High Stress** — Practice mindfulness, deep breathing exercises, or yoga. Consider professional counseling.")
        if physical_activity == "Low":
            recommendations.append("🟡 **Low Activity** — Start with brisk walking 30 min/day, 5 days/week. Gradually increase intensity.")

        if not recommendations:
            recommendations.append("✅ **Great job!** Your vitals are within healthy ranges. Keep up your current lifestyle!")

        for rec in recommendations:
            st.markdown(rec)

    else:
        # Default state
        st.markdown("""
        <div style="text-align: center; padding: 4rem 2rem;">
            <h2 style="color: #7c3aed; font-size: 1.8rem;">👈 Fill in the patient details</h2>
            <p style="color: #a0a0a0; font-size: 1.1rem; max-width: 500px; margin: 1rem auto;">
                Enter the patient's health parameters in the sidebar and click
                <strong>"Predict Risk"</strong> to get an AI-powered risk assessment.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Show model info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h4>Model</h4>
                <h2>{metadata['model_name']}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h4>Accuracy</h4>
                <h2>{metadata['accuracy']*100:.1f}%</h2>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h4>CV Score</h4>
                <h2>{metadata['cv_mean']*100:.1f}%</h2>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h4>Features</h4>
                <h2>{metadata['n_features']}</h2>
            </div>
            """, unsafe_allow_html=True)


# ╭─────────────────────────────────────────────────────╮
# │  TAB 2: Data Explorer                               │
# ╰─────────────────────────────────────────────────────╯
with tab2:
    st.markdown("### 📊 Dataset Overview")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", f"{len(df_full):,}")
    with col2:
        st.metric("Features", f"{len(df_full.columns) - 2}")  # minus risk_score & risk_category
    with col3:
        st.metric("Risk Classes", "3")

    st.markdown("---")

    # Risk distribution
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Risk Category Distribution")
        risk_counts = df_full["risk_category"].value_counts()
        colors = {"Low": "#00b09b", "Medium": "#f7971e", "High": "#e53935"}
        fig_pie = px.pie(
            values=risk_counts.values,
            names=risk_counts.index,
            color=risk_counts.index,
            color_discrete_map=colors,
            hole=0.45,
        )
        fig_pie.update_layout(
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#e0e0e0"),
            legend=dict(font=dict(color="#e0e0e0")),
        )
        fig_pie.update_traces(textinfo="percent+label", textfont_size=13)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.markdown("#### Age Distribution by Risk")
        fig_age = px.histogram(
            df_full, x="age", color="risk_category",
            color_discrete_map=colors,
            barmode="overlay", opacity=0.7,
            nbins=30,
        )
        fig_age.update_layout(
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#e0e0e0"),
            xaxis=dict(gridcolor="#2d2b55", color="#a0a0a0"),
            yaxis=dict(gridcolor="#2d2b55", color="#a0a0a0"),
            legend_title_text="Risk",
        )
        st.plotly_chart(fig_age, use_container_width=True)

    # Correlation scatter
    st.markdown("#### 🔬 Feature Correlation Explorer")
    numeric_cols = df_full.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "risk_score"]

    col1, col2 = st.columns(2)
    with col1:
        x_feature = st.selectbox("X-axis feature", numeric_cols, index=numeric_cols.index("age"))
    with col2:
        y_feature = st.selectbox("Y-axis feature", numeric_cols, index=numeric_cols.index("bmi"))

    fig_scatter = px.scatter(
        df_full, x=x_feature, y=y_feature, color="risk_category",
        color_discrete_map=colors,
        opacity=0.6,
        hover_data=["age", "systolic_bp", "blood_sugar", "bmi"],
    )
    fig_scatter.update_layout(
        height=450,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#e0e0e0"),
        xaxis=dict(gridcolor="#2d2b55", color="#a0a0a0"),
        yaxis=dict(gridcolor="#2d2b55", color="#a0a0a0"),
        legend_title_text="Risk",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Data table
    st.markdown("#### 📋 Raw Data Preview")
    st.dataframe(
        df_full.head(100).style.background_gradient(cmap="RdYlGn_r", subset=["risk_score"]),
        use_container_width=True,
        height=400,
    )


# ╭─────────────────────────────────────────────────────╮
# │  TAB 3: Model Insights                              │
# ╰─────────────────────────────────────────────────────╯
with tab3:
    st.markdown("### 🤖 Model Performance & Insights")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Model Type</h4>
            <h2>{metadata['model_name']}</h2>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Test Accuracy</h4>
            <h2>{metadata['accuracy']*100:.1f}%</h2>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Cross-Val (5-fold)</h4>
            <h2>{metadata['cv_mean']*100:.1f}% ± {metadata['cv_std']*100:.1f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Feature importance chart
    st.markdown("#### 📈 Feature Importance")
    feat_imp = metadata.get("feature_importances", {})
    if feat_imp:
        feat_df = pd.DataFrame(
            sorted(feat_imp.items(), key=lambda x: x[1], reverse=True),
            columns=["Feature", "Importance"],
        )

        fig_imp = px.bar(
            feat_df, x="Importance", y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#312e81", "#7c3aed", "#a78bfa", "#c4b5fd"],
        )
        fig_imp.update_layout(
            height=500,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#e0e0e0"),
            xaxis=dict(gridcolor="#2d2b55", color="#a0a0a0", title="Importance Score"),
            yaxis=dict(color="#e0e0e0", autorange="reversed"),
            coloraxis_showscale=False,
            margin=dict(l=0),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    # How the model works
    st.markdown("---")
    st.markdown("#### 🧠 How It Works")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="info-box">
            <h4>1️⃣ Data Collection</h4>
            <p>Patient vitals, metabolic markers, and lifestyle factors are collected as input features for the model.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="info-box">
            <h4>2️⃣ Feature Engineering</h4>
            <p>Raw data is preprocessed with encoding, scaling, and derived features (BP ratio, age×BMI interaction).</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="info-box">
            <h4>3️⃣ ML Prediction</h4>
            <p>An ensemble classifier analyzes the processed features and outputs risk probabilities for Low, Medium, and High categories.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <br>
    <div class="info-box" style="border-color: #ef4444;">
        <h4>⚠️ Disclaimer</h4>
        <p>This tool is for <strong>educational and demonstration purposes only</strong>. It should NOT be used for actual medical diagnosis. 
        Always consult qualified healthcare professionals for medical decisions.</p>
    </div>
    """, unsafe_allow_html=True)
