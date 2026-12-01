import pandas as pd 
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
import joblib 


df = pd.read_csv("C:\\Users\\jayap\\OneDrive\\Desktop\\Benguluru House Price Dataset.csv")
# print(df)
# print(df.columns)

# print(df.info)

## Check NaN values

# print(df.isnull().sum())

df.drop(["society" , "availability"] , axis = 1 , inplace = True)
df.dropna(inplace = True)

## Check Duplicates

# print(df.duplicated().sum())
df.drop_duplicates(inplace = True)


df["bhk"] = df["size"].apply(
    lambda x: int(x.split()[0])
)

df.drop("size" , axis = 1 , inplace = True)

# print(df["total_sqft"].unique()[:30])

def convert_sqft(x):
    
    tokens = x.split('-')
    
    if len(tokens) == 2:
        return (
            float(tokens[0]) +
            float(tokens[1])
        ) / 2
    
    try:
        return float(x)
    
    except:
        return None

df["total_sqft"] = df["total_sqft"].apply(convert_sqft)

# print(df["total_sqft"].isnull().sum())
df.dropna(inplace = True)

df.reset_index(
    drop=True,
    inplace=True
)

df["price_per_sqft"] = (
    df["price"] * 100000
) / df["total_sqft"]

df["location"] = df["location"].apply(
    lambda x: x.strip()
)

def remove_pps_outliers(df):

    result = pd.DataFrame()

    for location, subdf in df.groupby("location"):

        mean = subdf["price_per_sqft"].mean()
        std = subdf["price_per_sqft"].std()

        filtered = subdf[
            (subdf["price_per_sqft"] >= mean - std)
            &
            (subdf["price_per_sqft"] <= mean + std)
        ]

        result = pd.concat(
            [result, filtered],
            ignore_index=True
        )

    return result

df = remove_pps_outliers(df)

df.drop ("price_per_sqft" , axis = 1 , inplace = True)

# print(df["area_type"].value_counts()) 

## Apply One hot Encoder on area_type column 

ohe = OneHotEncoder (sparse_output = False , dtype = int , drop = "first")

ohe_scalled = ohe.fit_transform(df[["area_type"]])
cols = ohe.get_feature_names_out()
# print(cols)

new = pd.DataFrame(data = ohe_scalled , columns = cols)

df = pd.concat ([df , new] , axis = 1)
joblib.dump(df["area_type"].unique().tolist() , "Area_Types.pkl")

df.drop("area_type" , axis = 1 , inplace = True)

# print(df["location"].value_counts())


location_stats = df["location"].value_counts() 

location_stats_less_than_10 = location_stats[location_stats <= 10]

# print(len(location_stats_less_than_10))

df["location"] = df["location"].apply(
    lambda x: "other"
    if location_stats[x] <= 10
    else x
)

# print(df["location"].value_counts())

df = pd.get_dummies(
    df,
    columns=["location"],
    drop_first=True,
    dtype=int
)

df["sqft_per_bhk"] = (
    df["total_sqft"] / df["bhk"]
)

df["bath_per_bhk"] = (
    df["bath"] / df["bhk"]
)

df["balcony_per_bhk"] = (
    df["balcony"] / df["bhk"]
)

# print(df["sqft_per_bhk"].describe())

df = df[
    df["sqft_per_bhk"] >= 300
]

df = df[
    df["bath"] <= df["bhk"] + 2
]

## Apply train test split 

x = df.drop("price" , axis = 1)
y = df["price"]

X_train , X_test , y_train , y_test = train_test_split (x , y , test_size = 0.2 , random_state = 42)

feature_columns = X_train.columns

# print(df["price"].describe())

gbr = GradientBoostingRegressor(n_estimators = 500 , learning_rate = 0.05 , max_depth = 4 , random_state = 42)
gbr.fit(X_train , y_train)
y_pred = gbr.predict(X_test)

joblib.dump(gbr, "HousePrice_gbr_model.pkl")
joblib.dump(feature_columns, "Feature_Columns.pkl")

score = r2_score (y_test , y_pred)
# print(score)




