# -*- coding: utf-8 -*-
"""
Created on Wed Dec 31 15:35:00 2025

@author: Asus
"""

import streamlit as st
import joblib
import numpy as np

# Load model
@st.cache_resource
def load_model():
    return joblib.load("D:/University/Students/Rahimpuor/classifier.pkl")

model = load_model()

st.title("🧠 RNA-cleaving 10–23 DNAzyme ")

st.write("Enter 10–23 DNAzyme feature values to get a prediction")

features_5 = ['Internal_Energy','Binding_Energy', 'Homodimer_Energy', 
              'RNA_Cost_Energy', 'Total_Energy']



# Example input fields
feature1 = st.number_input("Internal_Energy", value=0.0)
feature2 = st.number_input("Binding_Energy", value=0.0)
feature3 = st.number_input("Homodimer_Energy", value=0.0)
feature4 = st.number_input("RNA_Cost_Energy", value=0.0)
feature5 = st.number_input("Total_Energy", value=0.0)



if st.button("Predict"):
    X = np.array([[feature1, feature2, feature3, feature4, feature5 ]])
    pred = model.predict(X)
    prob = model.predict_proba(X)

    st.success(f"Prediction: **{pred[0]}**")
    st.write("Class probabilities:")
    st.write(prob)

uploaded_file = st.file_uploader("Upload CSV", type="csv")

if uploaded_file:
    import pandas as pd
    df = pd.read_csv(uploaded_file)
    preds = model.predict(df)
    st.write(df.assign(Prediction=preds))


