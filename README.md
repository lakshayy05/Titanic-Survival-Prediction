# Titanic Survival Prediction 🚢

A Machine Learning web application that predicts the survival of Titanic passengers based on their demographics and ticket information. This project demonstrates the end-to-end Data Science workflow, from EDA and Feature Engineering to Model Deployment using **Streamlit**.

## 🚀 Project Overview

The sinking of the Titanic is one of the most infamous shipwrecks in history. This project applies Machine Learning to predict which passengers were likely to survive.
* **Backend:** Trained on the classic Titanic dataset using **Support Vector Machines (SVM)**.
* **Frontend:** Interactive web app where users can simulate different passenger profiles.

## 📂 Project Structure

```text
Titanic-Survival-Prediction/
│
├── app.py                   # 🖥️ Frontend: Streamlit Web Application
├── Titanic_survival.ipynb   # 📓 Backend: Analysis, Feature Engineering & Modeling
├── titanic_model.pkl        # 📦 Artifact: Trained SVM Model
├── titanic_scaler.pkl       # ⚖️ Artifact: StandardScaler for normalization
├── requirements.txt         # ⚙️ Dependencies
└── README.md                # 📄 Documentation


📊 Workflow & Analysis
1. Exploratory Data Analysis (EDA)
Data Cleaning: Handled missing values in age and dropped irrelevant columns like deck and embark_town.
Feature Engineering:
Encoding: Converted sex and embarked categorical data into numeric values.
New Features: Utilized the alone feature to capture family status.
Scaling: Applied StandardScaler to normalize features for distance-based algorithms.

2. Model Selection
I implemented and compared multiple algorithms including:
Logistic Regression
K-Nearest Neighbors (KNN)
Naive Bayes
Decision Tree
Support Vector Machine (SVM) ✅ (Selected for Deployment)

3. Deployment
The final model is deployed using Streamlit, providing a user-friendly interface to test predictions in real-time.
