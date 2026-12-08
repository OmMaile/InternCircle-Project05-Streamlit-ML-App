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
#### InternCircle Submission Modal Fields
* **Link to your work:** `[https://github.com/OmMaile/InternCircle-Project05-Streamlit-ML-App](https://github.com/OmMaile/InternCircle-Project05-Streamlit-ML-App)`[cite: 33]
* **Live demo link (optional):** Paste your live `[https://....streamlit.app](https://....streamlit.app)` URL from Streamlit Community Cloud[cite: 5, 33]!
* **Submission notes:**
  ```text
  Deployed an interactive Titanic Survival Prediction web app using Streamlit, Scikit-Learn, and Joblib:
  - Serialized the trained DecisionTreeClassifier (max_depth=4, 79.72% test accuracy) into model.joblib and cached model loading with @st.cache_resource.
  - Built interactive input widgets (ticket class selectbox, sex radio button, age and fare sliders) matching the exact training feature order ["pclass", "sex", "age", "fare"].
  - Displayed live survival probability via st.metric alongside graceful error handling for missing model files and invalid inputs, and deployed publicly on Streamlit Community Cloud.
