# ==========================================================
# MANUAL TESTING CODE FOR HEALTHCARE PREDICTION
# ==========================================================

import pandas as pd
import joblib

# ==========================================================
# LOAD SAVED MODEL
# ==========================================================
model = joblib.load("healthcare_randomforest_model.pkl")

# ==========================================================
# LOAD LABEL ENCODERS
# ==========================================================
label_encoders = joblib.load("label_encoders.pkl")

# ==========================================================
# MANUAL INPUT FROM USER
# ==========================================================
print("\n========== ENTER PATIENT DETAILS ==========\n")

age = int(input("Enter Age: "))
gender = input("Enter Gender (Male/Female): ")
blood_type = input("Enter Blood Type (A+, B+, O+, AB+ etc): ")
insurance = input("Enter Insurance Provider: ")
billing = float(input("Enter Billing Amount: "))
admission = input("Enter Admission Type: ")
medication = input("Enter Medication: ")
test_result = input("Enter Test Result: ")

# ==========================================================
# ENCODE INPUTS
# ==========================================================
gender_encoded = label_encoders['Gender'].transform([gender])[0]

blood_encoded = label_encoders['Blood Type'].transform([blood_type])[0]

insurance_encoded = label_encoders['Insurance Provider'].transform([insurance])[0]

admission_encoded = label_encoders['Admission Type'].transform([admission])[0]

medication_encoded = label_encoders['Medication'].transform([medication])[0]

test_encoded = label_encoders['Test Results'].transform([test_result])[0]

# ==========================================================
# CREATE INPUT DATAFRAME
# ==========================================================
input_data = pd.DataFrame([{
    'Age': age,
    'Gender': gender_encoded,
    'Blood Type': blood_encoded,
    'Insurance Provider': insurance_encoded,
    'Billing Amount': billing,
    'Admission Type': admission_encoded,
    'Medication': medication_encoded,
    'Test Results': test_encoded
}])

# ==========================================================
# PREDICTION
# ==========================================================
prediction = model.predict(input_data)

# ==========================================================
# DECODE PREDICTION
# ==========================================================
predicted_condition = label_encoders['Medical Condition'].inverse_transform(prediction)

# ==========================================================
# OUTPUT
# ==========================================================
print("\n========== PREDICTION RESULT ==========\n")

print("Predicted Medical Condition :", predicted_condition[0])

print("\n✅ Prediction Completed!")
