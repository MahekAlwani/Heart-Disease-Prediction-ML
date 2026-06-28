import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load('models/model_joblib_heart')

# App UI
st.title("❤️ Heart Disease Prediction")

# Input widgets in two columns
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=52)
    sex = st.selectbox("Gender", ["Male", "Female"], index=0)
    cp = st.selectbox("Chest Pain Type", 
                     ["Typical angina (0)", "Atypical angina (1)", 
                      "Non-anginal pain (2)", "Asymptomatic (3)"], 
                     index=0)
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 
                              min_value=80, max_value=200, value=125)
    chol = st.number_input("Serum Cholesterol (mg/dl)", 
                          min_value=100, max_value=600, value=212)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", 
                      ["No (0)", "Yes (1)"], index=0)
    
    with col2:
     restecg = st.selectbox("Resting Electrocardiographic Results",
                          ["Normal (0)", 
                           "ST-T wave abnormality (1)",
                           "Left ventricular hypertrophy (2)"], 
                          index=0)
    thalach = st.number_input("Maximum Heart Rate Achieved",
                            min_value=60, max_value=220, value=168)
    exang = st.selectbox("Exercise Induced Angina",
                        ["No (0)", "Yes (1)"], index=0)
    oldpeak = st.number_input("ST Depression Induced by Exercise",
                            min_value=0.0, max_value=6.2, value=1.0, step=0.1)
    slope = st.selectbox("Slope of Peak Exercise ST Segment",
                        ["Upsloping (0)", "Flat (1)", "Downsloping (2)"],
                        index=1)
    ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy",
                     ["0", "1", "2", "3"], index=2)
    thal = st.selectbox("Thalassemia",
                       ["Normal (0)", "Fixed defect (1)", 
                        "Reversible defect (2)", "Not described (3)"],
                       index=3)
    
    # Convert inputs to numerical values
def parse_inputs():
    return {
        'age': age,
        'sex': 1 if sex.startswith("Male") else 0,
        'cp': int(cp[0]),
        'trestbps': trestbps,
        'chol': chol,
        'fbs': 1 if fbs.startswith("Yes") else 0,
        'restecg': int(restecg[0]),
        'thalach': thalach,
        'exang': 1 if exang.startswith("Yes") else 0,
        'oldpeak': oldpeak,
        'slope': int(slope[0]),
        'ca': int(ca),
        'thal': int(thal[0])
    }

# Predict button
if st.button("Predict Heart Disease Risk"):
    input_dict = parse_inputs()
    input_df = pd.DataFrame([input_dict])
    
    try:
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1] * 100

        st.markdown("---")
        if prediction == 1:
            st.error(f" High Risk of Heart Disease ({probability:.1f}% probability)")
        else:
            st.success(f" Low Risk of Heart Disease ({probability:.1f}% probability)")
            
        st.markdown("### Input Summary")
        st.dataframe(input_df)

    except Exception as e:
        st.error(f"An error occurred: {str(e)}")

        # Add some information in the sidebar
with st.sidebar:
    st.header("About This App")
