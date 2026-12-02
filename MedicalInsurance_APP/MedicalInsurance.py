import pandas as pd 
import numpy as np 
import os
import joblib 
import streamlit as st

# lr = joblib.load("MedicalInsurance_model.pkl")
# feature_columns = joblib.load("MedicalInsurance_Feature_Columns.pkl")

BASE_DIR = os.path.dirname(__file__)

@st.cache_resource
def load_model() :
    return joblib.load(os.path.join(BASE_DIR, "MedicalInsurance_model.pkl"))

@st.cache_resource
def load_feature_columns() :
    return joblib.load(os.path.join(BASE_DIR, "MedicalInsurance_Feature_Columns.pkl"))

lr = load_model()
feature_columns = load_feature_columns()

def predict_claim():

    st.title("🏥 Medical Insurance Claim Prediction")

    st.subheader(
        "Estimate your medical insurance claim amount using machine learning."
    )

    st.markdown(
        """
        Fill in your personal, health, policy, and hospitalization details
        to get an estimated claim amount instantly.
        """
    )
    
    gender = st.selectbox("Select Gender" , ["Male" , "Female"])
    age = st.number_input(" Enter Age" , min_value = 18 , max_value = 100 , value = 30)
    marital_status = st.selectbox("Marital Status" , ["Single", "Married", "Divorced", "Widowed"])
    state = state = st.selectbox(
    "State",
    [
        "Delhi",
        "Karnataka",
        "Maharashtra",
        "Tamil Nadu",
        "Uttar Pradesh",
        "West Bengal"
    ]
    )
    city = city = st.selectbox(
    "City",
    [
        "Bengaluru",
        "Chennai",
        "Coimbatore",
        "Kanpur",
        "Kolkata",
        "Lucknow",
        "Mumbai",
        "Mysuru",
        "Nagpur",
        "New Delhi",
        "Noida",
        "Pune"
    ]
    )

    occupation_type = st.selectbox("Occupation Type" , ["Salaried", "Self-employed", "Business", "Student", "Retired"])

    annual_income = float(
        st.number_input("Annual Income (₹)" , min_value = 0.0)
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0
    )

    tobacco_usage = st.selectbox(
        "Tobacco Usage",
        ["none", "smoking", "chewing", "both"]
    )

    alcohol_units = st.number_input(
        "Alcohol Units Per Week",
        min_value=0.0
    )

    activity = st.selectbox(
        "Physical Activity Level",
        [
        "Low (Little or No Exercise)",
        "Moderate (3-5 Days/Week)",
        "High (Daily Exercise)"

        ]
    )

    activity_map = {
        "Low (Little or No Exercise)": "low",
        "Moderate (3-5 Days/Week)": "moderate",
        "High (Daily Exercise)": "high"
    }

    activity = activity_map

    diet = st.selectbox(
        "Diet Type",
        ["veg", "non-veg", "vegan", "eggetarian"]
    )

    diabetes = st.selectbox(
        "Do You Have Diabetes?",
        ["No", "Yes"]
    )

    diabetes = 1 if diabetes == "Yes" else 0

    hypertension = st.selectbox(
        "Do You Have Hypertension?",
        ["No", "Yes"]
    )

    hypertension = 1 if hypertension == "Yes" else 0

    family_history = st.selectbox(
        "Family History of Heart Disease?",
        ["No", "Yes"]
    )

    family_history = 1 if family_history == "Yes" else 0

    stress = st.number_input(
        "Stress Level Score",
        min_value=1,
        max_value=10,
        value=5
    )

    policy_type = st.selectbox(
        "Insurance Plan Type",
        ["Individual", "Family Floater", "Senior Citizen"]
    )

    if policy_type == "Individual" :

        policy_type = "individual"

    elif policy_type == "Family Floater" :

        policy_type = "family_floater" 

    else : 

        policy_type = "senior_citizen"

    sum_insured = st.number_input(
        "Coverage Amount (₹)",
        min_value=0.0
    )

    hospital_tier = st.selectbox(
        "Hospital Type",
        ["Large Private Hospital" , "Small Private Hospital" , "Government Hospital"]
    )

    if hospital_tier == "Large Private Hospital" :

        hospital_tier = "private_corporate"

    elif hospital_tier == "Small Private Hospital" :

        hospital_tier = "private_small"

    else :

        hospital_tier = "govt"

    room_category = st.selectbox(
        "Room Category",
        ["General", "Semi-Private", "Private", "Deluxe"]
    )

    if room_category == "General" :

        room_category = "general"

    elif room_category == "Semi-Private" :

        room_category = "semi-private"

    elif room_category == "Private" :

        room_category = "private"

    else :

        room_category = "deluxe"

    icu_days = st.number_input(
        "ICU Days",
        min_value=0
    )

    stay = st.number_input(
        "Length of Hospital Stay (Days)",
        min_value=0
    )

    cashless_claim = st.selectbox(
        "Cashless Claim",
        ["yes", "no"]
    )

    agent_channel = st.selectbox(
        "How Did You Purchase Your Insurance?",
        ["Through Insurance Agent", "Insurance Comparison Website", "Online Website/App", "BankAssurance"]
    )


    if agent_channel == "Through Insurance Agent" :

        agent_channel = "agent"

    elif agent_channel == "Online Website/App" :

        agent_channel = "online"

    elif agent_channel == "Insurance Comparison Website" :

        agent_channel = "aggregator"

    else :

        agent_channel = "bancassurance"


    hospital_bill = st.number_input(
        "Hospital Bill Amount (₹)",
        min_value=0.0
    )

    pre_expense = st.number_input(
        "Pre-Hospitalization Expenses (₹)",
        min_value=0.0
    )

    post_expense = st.number_input(
        "Post-Hospitalization Expenses (₹)",
        min_value=0.0
    )

    non_payable = st.number_input(
        "Expenses Not Covered by Insurance (₹)",
        min_value=0.0
    )

    deductible = st.number_input(
        "Your Initial Contribution (₹)",
        min_value=0.0
    )

    copay = st.number_input(
        "Amount You Need to Pay Along with Insurance (₹)",
        min_value=0.0
    )

    x = np.zeros(len(feature_columns))

    # Numerical columns

    x[feature_columns.get_loc("age")] = age
    x[feature_columns.get_loc("annual_income_inr")] = annual_income
    x[feature_columns.get_loc("bmi")] = bmi
    x[feature_columns.get_loc("alcohol_units_per_week")] = alcohol_units
    x[feature_columns.get_loc("has_diabetes")] = diabetes
    x[feature_columns.get_loc("has_hypertension")] = hypertension
    x[feature_columns.get_loc("family_history_cardiac")] = family_history
    x[feature_columns.get_loc("stress_level_score")] = stress
    x[feature_columns.get_loc("sum_insured")] = sum_insured
    x[feature_columns.get_loc("icu_days")] = icu_days
    x[feature_columns.get_loc("length_of_stay")] = stay
    x[feature_columns.get_loc("hospital_bill_amount")] = hospital_bill
    x[feature_columns.get_loc("pre_hospitalization_expense")] = pre_expense
    x[feature_columns.get_loc("post_hospitalization_expense")] = post_expense
    x[feature_columns.get_loc("non_payable_items")] = non_payable
    x[feature_columns.get_loc("deductible_amount")] = deductible
    x[feature_columns.get_loc("co_pay_amount")] = copay

    # Encoded columns

    cols = [
        f"gender_{gender}",
        f"marital_status_{marital_status}",
        f"state_{state}",
        f"city_{city}",
        f"occupation_type_{occupation_type}",
        f"tobacco_usage_{tobacco_usage}",
        f"physical_activity_level_{activity}",
        f"diet_type_{diet}",
        f"policy_type_{policy_type}",
        f"hospital_tier_{hospital_tier}",
        f"room_category_{room_category}",
        f"cashless_claim_{cashless_claim}",
        f"agent_channel_{agent_channel}"
    ]

    for col in cols:

        if col in feature_columns:

            x[
                feature_columns.get_loc(col)
            ] = 1

    input_df = pd.DataFrame(
        [x],
        columns=feature_columns
    )

    if st.button("🔍 Predict Claim Amount") :


        prediction = lr.predict(input_df)

        st.success(
            f"💰 Estimated Claim Amount: ₹ {prediction[0]:,.2f}"
        )

    st.markdown("---")
    st.caption(
        "⚠️ Disclaimer: This prediction is generated using a machine learning model and should be used for estimation purposes only. Actual claim approval and settlement may vary according to the insurance provider's policy terms and conditions."
    )


predict_claim()