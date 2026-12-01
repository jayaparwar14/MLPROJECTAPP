import pandas as pd 
import numpy as np 
import streamlit as st
import joblib 
import os

st.set_page_config(
    page_title="Bangalore House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

BASE_DIR = os.path.dirname(__file__)

@st.cache_resource
def load_model() :
    return joblib.load(os.path.join(BASE_DIR, "HousePrice_gbr_model.pkl"))

@st.cache_resource
def load_feature_columns() :
    return joblib.load(os.path.join(BASE_DIR, "Feature_Columns.pkl"))

@st.cache_resource
def load_area_type() :
    return joblib.load(os.path.join(BASE_DIR, "Area_Types.pkl"))

gbr = load_model()
feature_columns = load_feature_columns()
area_types = load_area_type()



def predict_price():

    st.title("🏠 Bangalore House Price Prediction System")

    st.subheader(
    "Enter Property Details Below To Estimate House Price"
    )

    st.write(
    """
    This application uses a Gradient Boosting Regression model
    trained on Bangalore housing data to predict property prices
    based on location, area type, square footage, BHK, bathrooms,
    and balconies.
    """
    )

    locations = sorted([ col.replace("location_", "") for col in feature_columns if col.startswith("location_")])


    location = st.selectbox("Select Location" , locations)
    area_type = st.selectbox("Select Area Type" , area_types)
    total_sqft = st.number_input("Total Sqft" , min_value = 100.0 , step = 50.0)
    bath = st.number_input("Bathrooms" , min_value = 1 , step = 1)
    balcony = st.number_input("Balconies" , min_value = 0 , step = 1)
    bhk = st.number_input("BHK" , min_value = 1 , step = 1)

    if st.button("Predict Price") :

        x = np.zeros(len(feature_columns))

        x[feature_columns.get_loc("total_sqft")] = total_sqft
        x[feature_columns.get_loc("bath")] = bath
        x[feature_columns.get_loc("balcony")] = balcony
        x[feature_columns.get_loc("bhk")] = bhk

        x[feature_columns.get_loc("sqft_per_bhk")] = total_sqft / bhk
        x[feature_columns.get_loc("bath_per_bhk")] = bath / bhk
        x[feature_columns.get_loc("balcony_per_bhk")] = balcony / bhk

        area_column = f"area_type_{area_type}"

        if area_column in feature_columns:
            x[feature_columns.get_loc(area_column)] = 1

        location_column = f"location_{location}"

        if location_column in feature_columns:
            x[feature_columns.get_loc(location_column)] = 1

        else:

            if "location_other" in feature_columns:
                x[feature_columns.get_loc("location_other")] = 1

        input_df = pd.DataFrame(
        [x],
        columns=feature_columns
        )    

        with st.spinner("Predicting Price..."):
            prediction = gbr.predict(input_df)

        st.markdown("### Prediction Result")
        st.success(f"🏠 Estimated Property Price: ₹ {prediction[0]:.2f} Lakhs")


    st.markdown("---")
    st.caption(
        "🚀 Powered by Gradient Boosting, Python, and Streamlit"
    )

predict_price()