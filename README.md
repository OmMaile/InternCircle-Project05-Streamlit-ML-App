# Project 05: Interactive ML Web App (Titanic Survival Predictor)

**Internship Track:** Data Science & AI — InternCircle  
**Tech Stack:** Python 3, Streamlit, Scikit-Learn, Joblib, Pandas

## Overview
An end-to-end deployed machine learning web application wrapping a trained `DecisionTreeClassifier(max_depth=4)` (**79.72% unseen test accuracy**) into an interactive Streamlit interface.

## Key Features
- **Resource Caching (`@st.cache_resource`):** Loads `model.joblib` once into memory for instant predictions across user interactions.
- **Interactive Controls:** Ticket class selector (`1st`, `2nd`, `3rd`), biological sex radio buttons, and age/fare sliders with validated bounds.
- **Real-Time Probability Output:** Computes `predict_proba` on an ordered DataFrame (`["pclass", "sex", "age", "fare"]`) and displays survival probability via `st.metric`.
- **Graceful Error Handling:** Displays user-friendly error alerts if `model.joblib` is missing or inputs are out of range.

## Sample Prediction Screenshot
![Streamlit App Prediction](prediction_screenshot.png)

## Run Locally
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
