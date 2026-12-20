import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by pipeline
model_path = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
model = joblib.load(model_path)

st.title("Tourism Product Prediction")
st.write("""
This application predicts whether a customer will buy a tourism product or not.
Enter the customer's information and click the "Predict" button to get a prediction.
""")

# Input fields according to the expected feature schema and values
Age = st.number_input("Age", min_value=18, max_value=100, value=30)
TypeofContact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
CityTier = st.selectbox("City Tier", [1, 2, 3])
DurationOfPitch = st.number_input("Duration of Pitch", min_value=1, max_value=100, value=20)
Occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Freelancer"])
Gender = st.selectbox("Gender", ["Male", "Female"])
NumberOfPersonVisiting = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=2)
NumberOfFollowups = st.number_input("Number of Followups", min_value=1, max_value=10, value=2)
ProductPitched = st.selectbox("Product Pitched", ["Deluxe", "Standard", "Basic", "Super Deluxe", "King"])
PreferredPropertyStar = st.selectbox("Preferred Property Star", [3, 4, 5])
MaritalStatus = st.selectbox("Marital Status", ["Married", "Single", "Divorced"])
NumberOfTrips = st.number_input("Number of Trips", min_value=1, max_value=20, value=2)
Passport_label = st.selectbox("Has Passport?", ["Yes", "No"])
Passport = 1 if Passport_label == "Yes" else 0
PitchSatisfactionScore = st.number_input("Pitch Satisfaction Score", min_value=1, max_value=5, value=3)
OwnCar_label = st.selectbox("Owns a Car?", ["Yes", "No"])
OwnCar = 1 if OwnCar_label == "Yes" else 0
NumberOfChildrenVisiting = st.number_input("Number of Children Visiting", min_value=0, max_value=10, value=0)
Designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
MonthlyIncome = st.number_input("Monthly Income", min_value=0, max_value=100000, value=20000)

# Put inputs into a DataFrame in the exact sequence expected by the preprocessor
input_data = pd.DataFrame({
    "Age": [Age],
    "TypeofContact": [TypeofContact],
    "CityTier": [CityTier],
    "DurationOfPitch": [DurationOfPitch],
    "Occupation": [Occupation],
    "Gender": [Gender],
    "NumberOfPersonVisiting": [NumberOfPersonVisiting],
    "NumberOfFollowups": [NumberOfFollowups],
    "ProductPitched": [ProductPitched],
    "PreferredPropertyStar": [PreferredPropertyStar],
    "MaritalStatus": [MaritalStatus],
    "NumberOfTrips": [NumberOfTrips],
    "Passport": [Passport],
    "PitchSatisfactionScore": [PitchSatisfactionScore],
    "OwnCar": [OwnCar],
    "NumberOfChildrenVisiting": [NumberOfChildrenVisiting],
    "Designation": [Designation],
    "MonthlyIncome": [MonthlyIncome]
})

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    result = "Customer will take the Tourism Product." if prediction == 1 else "Customer will not take the Tourism Product."
    st.subheader("Prediction Result:")
    st.success(f"The Model Predicts: {result}")
