import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set page configuration for a premium look
st.set_page_config(
    page_title="CardioShield | Heart Disease Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern typography, gradients, glassmorphism, and responsive layout
st.markdown("""
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        background: linear-gradient(135deg, #FF416C 0%, #FF4B2B 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        text-align: center;
    }
    
    .subtitle {
        color: #7f8c8d;
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 2rem;
    }

    /* Glassmorphism containers */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        padding: 25px;
        margin-bottom: 20px;
    }
    
    .glass-header {
        font-size: 1.4rem;
        font-weight: 600;
        color: #FF4B2B;
        border-bottom: 2px solid rgba(255, 75, 43, 0.2);
        padding-bottom: 10px;
        margin-bottom: 20px;
    }

    /* Input Styling tweaks */
    div.stSlider > div[data-baseweb="slider"] {
        margin-bottom: 10px;
    }
    
    /* Predict Button styling */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #FF416C 0%, #FF4B2B 100%);
        color: white;
        font-size: 1.2rem;
        font-weight: 600;
        padding: 14px 40px;
        border-radius: 30px;
        border: none;
        box-shadow: 0 4px 15px rgba(255, 75, 43, 0.4);
        transition: all 0.3s ease;
        width: 100%;
        margin-top: 20px;
        cursor: pointer;
    }
    
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(255, 75, 43, 0.6);
        background: linear-gradient(135deg, #FF4B2B 0%, #FF416C 100%);
    }

    /* Custom Result Cards */
    .result-card-high {
        background: linear-gradient(135deg, rgba(231, 76, 60, 0.15) 0%, rgba(192, 57, 43, 0.25) 100%);
        border: 1px solid rgba(231, 76, 60, 0.4);
        border-radius: 12px;
        padding: 25px;
        margin-top: 20px;
    }

    .result-card-low {
        background: linear-gradient(135deg, rgba(46, 204, 113, 0.15) 0%, rgba(39, 174, 96, 0.25) 100%);
        border: 1px solid rgba(46, 204, 113, 0.4);
        border-radius: 12px;
        padding: 25px;
        margin-top: 20px;
    }
    
    .result-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Title & Subtitle
st.markdown('<div class="main-title">CardioShield AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Predict Heart Disease Risk with Machine Learning</div>', unsafe_allow_html=True)

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.image("https://img.icons8.com/illustrations/external-gradient-tal-revivo/120/external-heart-cardiogram-isolated-on-white-background-healthcare-gradient-tal-revivo.png", width=120)
    st.markdown("### About CardioShield")
    st.write(
        "CardioShield is an interactive web application that uses a machine learning "
        "Logistic Regression model to predict the probability of coronary heart disease. "
        "The model is trained on the classic Kaggle Heart Disease dataset containing 1,025 patient records."
    )
    st.markdown("---")
    st.markdown("### Clinical Indicators Guide")
    st.markdown("**BP (trestbps):** Resting blood pressure (normal < 120 mm Hg)")
    st.markdown("**Cholesterol (chol):** Serum cholesterol (normal < 200 mg/dl)")
    st.markdown("**Max Heart Rate (thalach):** Maximum heart rate achieved during exercise")
    st.markdown("**ST Depression (oldpeak):** ST depression induced by exercise relative to rest")
    st.markdown("---")
    st.info("💡 Note: This tool is for educational and demo purposes only. Always consult a medical professional for advice.")

# ----------------- MODEL LOADING -----------------
MODEL_PATH = "heart_model.pkl"
model_loaded = False
model = None

if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        model_loaded = True
    except Exception as e:
        st.error(f"Error loading the model file: {e}")
else:
    st.warning("⚠️ Model file 'heart_model.pkl' not found! Please run the training script ('python train_model.py') first to generate the model file.")

# ----------------- MAIN LAYOUT / FORM -----------------
# We only render the form inputs if the model exists, or allow inputting and warn on predict
st.markdown('<p style="text-align: center; color: #95a5a6; font-size: 1.1rem;">Enter the patient\'s clinical metrics below to run the prediction model.</p>', unsafe_allow_html=True)

# We use streamlit columns to organize inputs cleanly
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="glass-card"><div class="glass-header">👤 Demographics & Vitals</div>', unsafe_allow_html=True)
    
    age = st.slider("Age (Years)", min_value=1, max_value=120, value=54, step=1, help="Age of the patient")
    
    sex_choice = st.selectbox("Sex", options=["Male", "Female"], index=0, help="Biological sex of the patient")
    sex = 1 if sex_choice == "Male" else 0
    
    trestbps = st.slider("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=130, step=1, help="Resting blood pressure on admission to hospital")
    
    chol = st.slider("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=240, step=1, help="Serum cholesterol level")
    
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="glass-card"><div class="glass-header">💓 Heart & Symptoms</div>', unsafe_allow_html=True)
    
    cp_map = {
        "Typical Angina": 0,
        "Atypical Angina": 1,
        "Non-anginal Pain": 2,
        "Asymptomatic": 3
    }
    cp_choice = st.selectbox("Chest Pain Type (cp)", options=list(cp_map.keys()), index=0, help="Chest pain category description")
    cp = cp_map[cp_choice]
    
    fbs_choice = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", options=["Yes", "No"], index=1, help="Fasting blood sugar level")
    fbs = 1 if fbs_choice == "Yes" else 0
    
    restecg_map = {
        "Normal": 0,
        "ST-T Wave Abnormality": 1,
        "Left Ventricular Hypertrophy": 2
    }
    restecg_choice = st.selectbox("Resting Electrocardiographic (restecg)", options=list(restecg_map.keys()), index=0, help="Resting ECG results")
    restecg = restecg_map[restecg_choice]
    
    thalach = st.slider("Max Heart Rate Achieved (thalach)", min_value=60, max_value=220, value=150, step=1, help="Maximum heart rate achieved during stress test")
    
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="glass-card"><div class="glass-header">🔬 Exercise & Tests</div>', unsafe_allow_html=True)
    
    exang_choice = st.selectbox("Exercise Induced Angina (exang)", options=["Yes", "No"], index=1, help="Chest pain brought on by exercise")
    exang = 1 if exang_choice == "Yes" else 0
    
    oldpeak = st.slider("ST Depression (oldpeak)", min_value=0.0, max_value=7.0, value=1.0, step=0.1, help="ST depression induced by exercise relative to rest")
    
    slope_map = {
        "Upsloping": 0,
        "Flat": 1,
        "Downsloping": 2
    }
    slope_choice = st.selectbox("ST Slope (slope)", options=list(slope_map.keys()), index=1, help="Slope of peak exercise ST segment")
    slope = slope_map[slope_choice]
    
    ca = st.selectbox("Number of Major Vessels (ca)", options=[0, 1, 2, 3, 4], index=0, help="Number of major vessels (0-4) colored by fluoroscopy")
    
    thal_map = {
        "Normal": 1,
        "Fixed Defect": 2,
        "Reversible Defect": 3,
        "None / Unknown": 0
    }
    thal_choice = st.selectbox("Thalassemia (thal)", options=list(thal_map.keys()), index=0, help="Thalassemia blood disorder type")
    thal = thal_map[thal_choice]
    
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------- PREDICTION LOGIC -----------------
# Let's align the predict button to the center
col_btn, col_btn_center, col_btn_right = st.columns([1, 2, 1])

with col_btn_center:
    predict_clicked = st.button("Analyze Cardiac Risk")

if predict_clicked:
    if not model_loaded:
        st.error("Error: Prediction cannot be run because the trained model ('heart_model.pkl') is missing. Please run 'python train_model.py' first!")
    else:
        # Create user input DataFrame in the exact feature order the model expects
        features = pd.DataFrame([{
            'age': age,
            'sex': sex,
            'cp': cp,
            'trestbps': trestbps,
            'chol': chol,
            'fbs': fbs,
            'restecg': restecg,
            'thalach': thalach,
            'exang': exang,
            'oldpeak': oldpeak,
            'slope': slope,
            'ca': ca,
            'thal': thal
        }])
        
        # Get prediction and probabilities
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        risk_probability = probabilities[1] * 100
        
        # Display Prediction Result Card
        if prediction == 1:
            st.markdown(f"""
            <div class="result-card-high">
                <div class="result-title" style="color: #e74c3c;">⚠️ High Risk Detected</div>
                <p style="font-size: 1.15rem; margin-bottom: 10px;">
                    Our machine learning model indicates that the patient is at <strong>high risk</strong> of heart disease.
                </p>
                <div style="font-size: 2rem; font-weight: 700; color: #e74c3c; margin: 15px 0;">
                    Risk Level: {risk_probability:.1f}%
                </div>
                <div style="font-size: 0.95rem; color: #f5f6fa; border-top: 1px solid rgba(255, 255, 255, 0.15); padding-top: 15px;">
                    <strong>Recommended Actions:</strong><br/>
                    1. Schedule an appointment with a Cardiologist for a comprehensive evaluation.<br/>
                    2. Maintain a low-sodium, heart-healthy diet and limit saturated fats.<br/>
                    3. Regularly monitor blood pressure and blood sugar levels.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card-low">
                <div class="result-title" style="color: #2ecc71;">✅ Low Risk Detected</div>
                <p style="font-size: 1.15rem; margin-bottom: 10px;">
                    Our machine learning model indicates that the patient is at <strong>low risk</strong> of heart disease.
                </p>
                <div style="font-size: 2rem; font-weight: 700; color: #2ecc71; margin: 15px 0;">
                    Risk Level: {risk_probability:.1f}%
                </div>
                <div style="font-size: 0.95rem; color: #f5f6fa; border-top: 1px solid rgba(255, 255, 255, 0.15); padding-top: 15px;">
                    <strong>Recommended Actions:</strong><br/>
                    1. Continue maintaining healthy eating habits and regular aerobic exercise.<br/>
                    2. Keep stress levels in check and get 7-8 hours of quality sleep.<br/>
                    3. Perform annual physical wellness checkups.
                </div>
            </div>
            """, unsafe_allow_html=True)
