import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- CONFIGURATION ---
st.set_page_config(page_title="Titanic Survival Predictor", layout="centered")

# --- LOAD SAVED ASSETS ---
try:
    model = joblib.load("titanic_model.pkl")
    scaler = joblib.load("titanic_scaler.pkl")
except FileNotFoundError:
    st.error("Error: Model files not found. Please ensure 'titanic_model.pkl' and 'titanic_scaler.pkl' are in the same folder.")
    st.stop()

st.title("🚢 Titanic Survival Prediction")
st.markdown("Enter the passenger details to check if they would have survived.")

# --- USER INPUTS ---
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], format_func=lambda x: f"Class {x}")
    sex = st.selectbox("Sex", ["Male", "Female"])
    age = st.slider("Age", 0, 100, 25)
    sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)

with col2:
    parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
    fare = st.number_input("Fare Price", 0.0, 600.0, 32.0)
    embarked = st.selectbox("Port of Embarkation", ["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"])
    alone = st.checkbox("Is traveling alone?")

# --- PREDICTION LOGIC ---
if st.button("Predict Survival"):
    try:
        # 1. Convert Categorical Inputs to Numbers (Encoding)
        # Based on your LabelEncoder logic: Female=0, Male=1
        sex_encoded = 1 if sex == "Male" else 0
        
        # Based on LabelEncoder: C=0, Q=1, S=2
        if "Cherbourg" in embarked:
            emb_encoded = 0
        elif "Queenstown" in embarked:
            emb_encoded = 1
        else:
            emb_encoded = 2 # Southampton
            
        # Alone: True=1, False=0
        alone_encoded = 1 if alone else 0

        # 2. Create DataFrame (Must match the order of columns in X from your notebook)
        # Columns: [pclass, sex, age, sibsp, parch, fare, embarked, alone]
        input_data = pd.DataFrame([[
            pclass, sex_encoded, age, sibsp, parch, fare, emb_encoded, alone_encoded
        ]], columns=['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked', 'alone'])

        # 3. Scale the Input (CRITICAL for SVM/KNN)
        input_scaled = scaler.transform(input_data)

        # 4. Predict
        prediction = model.predict(input_scaled)

        # 5. Display Result
        if prediction[0] == 1:
            st.success("✅ **Survived!** This passenger likely survived.")
            st.balloons()
        else:
            st.error("❌ **Did not survive.** Unfortunately, chances are low.")

    except Exception as e:
        st.error(f"An error occurred: {e}")

# --- SIDEBAR INFO ---
st.sidebar.info("This app uses a Support Vector Machine (SVM) model trained on the Titanic dataset.")