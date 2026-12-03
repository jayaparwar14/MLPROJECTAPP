import pandas as pd
import numpy as np
import streamlit as st
import os 
import joblib

BASE_DIR = os.path.dirname(__file__)

@st.cache_resource 
def load_model() :
    return joblib.load(os.path.join(BASE_DIR , "CarPrice_model.pkl"))

@st.cache_resource
def load_feature_columns() :
    return joblib.load(os.path.join(BASE_DIR , "CarPrice_Feature_Columns.pkl"))

gbr = load_model()
feature_columns = load_feature_columns()

def predict_price():

    st.title("🚗 Car Price Prediction App")
    st.subheader("Estimate the Resale Value of Your Car")

    st.markdown("---")

    city_options = {
        "Delhi NCR": "delhi-ncr",
        "Delhi": "delhi",
        "Hyderabad": "hyderabad",
        "Bangalore": "bangalore",
        "Noida": "noida",
        "Ahmedabad": "ahmedabad",
        "Pune": "pune",
        "Mumbai": "mumbai",
        "Gurgaon": "gurgaon",
        "Chennai": "chennai",
        "Lucknow": "lucknow",
        "Ghaziabad": "ghaziabad",
        "Kolkata": "kolkata",
        "Jaipur": "jaipur",
        "Chandigarh": "chandigarh",
        "Faridabad": "faridabad"
    }

    fuel_options = {
        "Petrol": "petrol",
        "Diesel": "diesel",
        "CNG": "cng",
        "Petrol + CNG": "petrol+cng",
        "Hybrid": "hybrid"
    }

    color_options = {
        "White": "white",
        "Grey": "grey",
        "Silver": "silver",
        "Red": "red",
        "Blue": "blue",
        "Black": "black",
        "Brown": "brown",
        "Orange": "orange",
        "Bronze": "bronze",
        "Green": "green",
        "Maroon": "maroon",
        "Beige": "beige",
        "Golden": "golden",
        "Purple": "purple",
        "Violet": "violet",
        "Yellow": "yellow"
    }

    body_options = {
        "Hatchback": "hatchback",
        "SUV": "suv",
        "Sedan": "sedan",
        "MUV": "muv",
        "Crossover": "crossover",
        "Wagon": "wagon"
    }

    transmission_options = {
        "Manual": "manual",
        "Automatic": "automatic"
    }

    make_options = [
        "Maruti Suzuki",
        "Hyundai",
        "Honda",
        "Tata",
        "Renault",
        "Kia",
        "Mahindra",
        "Ford",
        "Volkswagen",
        "Toyota",
        "Skoda",
        "Nissan",
        "MG Motors",
        "Datsun",
        "Audi",
        "BMW",
        "Chevrolet",
        "Volvo",
        "Jaguar"
    ]

    models = sorted([
        col.replace("model_", "")
        for col in feature_columns
        if col.startswith("model_")
    ])

    city_display = st.selectbox(
        "📍 Select City",
        list(city_options.keys())
    )
    city = city_options[city_display]

    make = st.selectbox(
        "🏭 Select Brand",
        make_options
    )

    model = st.selectbox(
        "🚘 Select Car Model",
        models
    )

    mileage = st.number_input(
        "🛣️ Mileage",
        min_value=0,
        step=1
    )

    make_year = st.number_input(
        "📅 Manufacturing Year",
        min_value=1990,
        max_value=2035,
        step=1
    )

    fuel_display = st.selectbox(
        "⛽ Fuel Type",
        list(fuel_options.keys())
    )
    fuel_type = fuel_options[fuel_display]

    no_of_owners = st.number_input(
        "👤 Number of Previous Owners",
        min_value=0,
        step=1
    )

    color_display = st.selectbox(
        "🎨 Car Color",
        list(color_options.keys())
    )
    color = color_options[color_display]

    body_display = st.selectbox(
        "🚙 Body Type",
        list(body_options.keys())
    )
    body_type = body_options[body_display]

    transmission_display = st.selectbox(
        "⚙️ Transmission",
        list(transmission_options.keys())
    )
    transmission = transmission_options[transmission_display]

    if st.button("🔮 Predict Car Price"):

        x = np.zeros(len(feature_columns))

        x[feature_columns.get_loc("mileage")] = mileage
        x[feature_columns.get_loc("make_year")] = make_year
        x[feature_columns.get_loc("no_of_owners")] = no_of_owners

        cols = [
            f"city_{city}",
            f"make_{make}",
            f"model_{model}",
            f"fuel_type_{fuel_type}",
            f"color_{color}",
            f"body_type_{body_type}",
            f"transmission_{transmission}"
        ]

        for col in cols:

            if col in feature_columns:

                x[feature_columns.get_loc(col)] = 1

        input_df = pd.DataFrame(
            [x],
            columns=feature_columns
        )

        prediction = gbr.predict(input_df)

        st.success(
            f"💰 Estimated Car Price: ₹ {prediction[0]:,.2f}"
        )

    st.markdown("---")
    st.caption(
        "Built with ❤️ using Python, Machine Learning & Streamlit"
    )


predict_price()
