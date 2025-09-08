import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import shap

# Load the data
@st.cache_data
def load_data():
    df = pd.read_csv('patient_appointments.csv')
    return df

data = load_data()

# Preprocessing
input_cols = data.columns.drop('ShowedUp')
X = data[input_cols]
y = data['ShowedUp'].map({'Yes': 1, 'No': 0})

def preprocess_input(row):
    # For categorical columns use same encoding as in training
    row = row.copy()
    cat_cols = X.select_dtypes(include=['object']).columns
    for c in cat_cols:
        for opt in data[c].unique():
            row[f'{c}_{opt}'] = int(row[c] == opt)
    row = row.drop(cat_cols, axis=1)
    row = row.reindex(columns=[col for col in X_enc.columns], fill_value=0)
    return row.values.reshape(1, -1)

# Prepare encoded features
X_enc = pd.get_dummies(X)

# Train a simple model
X_train, X_test, y_train, y_test = train_test_split(X_enc, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

def predict_single(row):
    arr = preprocess_input(row)
    proba = model.predict_proba(arr)[0,1]  # Probability of show-up
    prediction = 'Show Up' if proba >= 0.5 else 'No Show'
    return prediction, proba

# SHAP for explainability
explainer = shap.TreeExplainer(model)
def get_shap_rationale(row):
    arr = preprocess_input(row)
    shap_vals = explainer.shap_values(arr)
    feat_names = X_enc.columns.tolist()
    shap_df = pd.DataFrame({
        "Feature": feat_names, "SHAP Value": shap_vals[1][0]
    }).sort_values("SHAP Value", key=abs, ascending=False)
    rationale = ", ".join(f"{r.Feature} ({r['SHAP Value']:+.2f})" for _, r in shap_df.head(3).iterrows())
    return rationale

st.title("Patient Appointment Show Up Predictor")
st.write("""This dashboard helps predict whether a patient will show up to their appointment based on various details provided at the time of booking.
""")

with st.form(key='predict_form'):
    input_row = {}
    for col in X.columns:
        uniques = data[col].unique()
        if data[col].dtype == object:
            input_row[col] = st.selectbox(col, uniques)
        else:
            minv, maxv = int(data[col].min()), int(data[col].max())
            meanv = int(data[col].mean())
            input_row[col] = st.slider(col, minv, maxv, meanv)
    submitted = st.form_submit_button('Predict')

if submitted:
    pred, conf = predict_single(pd.Series(input_row))
    rationale = get_shap_rationale(pd.Series(input_row))
    st.success(f"Prediction: **{pred}** (Confidence: {conf:.2%})")
    st.info(f"**Top Factors:** {rationale}")
    st.caption("The features with largest impact on this prediction are shown above (absolute value in brackets).")
