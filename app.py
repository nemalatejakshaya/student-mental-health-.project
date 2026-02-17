import streamlit as st
import numpy as np
import pickle

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Mental Health Risk Prediction",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Mental Health Risk Prediction")
st.write("Enter your personal and behavioral features to predict mental health risk level.")

# -----------------------------
# Load model and scaler
# -----------------------------
@st.cache_resource
def load_artifacts():
    with open("New_RFmodel.pkl", "rb") as f:
        model = pickle.load(f)

    with open("New_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    # Optionally load feature names if you saved them
    # with open("feature_names.pkl", "rb") as f:
    #     feature_names = pickle.load(f)
    # return model, scaler, feature_names

    return model, scaler

model, scaler = load_artifacts()

# -----------------------------
# Input features (11 features)
# -----------------------------
# Replace these with your actual feature names used during training
Activity_Hours = st.number_input('Activity Hours', min_value=0.0, value=1.0)
Behavior_Issues = st.number_input('Behavior Issues', min_value=0.0, value=0.0)
Stress_Score = st.number_input('Stress Score', min_value=0.0, value=0.0)
Anxiety_Score = st.number_input('Anxiety Score', min_value=0.0, value=0.0)
Depression_Score = st.number_input('Depression Score', min_value=0.0, value=0.0)
Sleep_Hours = st.number_input('Sleep Hours', min_value=0.0, value=7.0)
Screen_Time = st.number_input('Screen Time (hours)', min_value=0.0, value=2.0)
Social_Interaction = st.number_input('Social Interaction Score', min_value=0.0, value=3.0)
Study_Hours = st.number_input('Study Hours', min_value=0.0, value=2.0)
Family_Support = st.number_input('Family Support Score', min_value=0.0, value=3.0)
Peer_Pressure = st.number_input('Peer Pressure Score', min_value=0.0, value=1.0)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Mental Health Risk"):

    # Create input array in the same order as training
    input_array = np.array([[Activity_Hours,
                             Behavior_Issues,
                             Stress_Score,
                             Anxiety_Score,
                             Depression_Score,
                             Sleep_Hours,
                             Screen_Time,
                             Social_Interaction,
                             Study_Hours,
                             Family_Support,
                             Peer_Pressure]])

    try:
        # Scale input
        scaled_input = scaler.transform(input_array)

        # Predict
        prediction = model.predict(scaled_input)

        # Map numeric prediction back to label
        risk_labels = {0: "Low", 1: "Medium", 2: "High"}
        predicted_label = risk_labels.get(prediction[0], prediction[0])

        st.success(f"🧠 Predicted Mental Health Risk Level: **{predicted_label}**")

    except ValueError as e:
        st.error(f"⚠️ Feature mismatch error: {e}\n\nMake sure all 11 features are entered in the correct order.")
