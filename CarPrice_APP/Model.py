import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.ensemble import GradientBoostingRegressor , RandomForestRegressor
import joblib 

df = pd.read_csv ("C:\\Users\\jayap\\OneDrive\\Desktop\\Indian Car Used Dataset.csv")
# print(df)

# print(df.columns)
# print(df.isnull().sum())
df.dropna(inplace = True)
# print(df.duplicated().sum())
df.drop_duplicates(inplace = True)

# print(df.dtypes)


# cat_cols = df.select_dtypes(exclude = "object").columns

# for col in cat_cols :

#     print(df[col].value_counts())


df.drop(["variant" , "latest_publish_date" , "registration_year"] , axis = 1 , inplace = True)
# print(df[["make_year", "registration_year"]].corr())

df["fuel_type"] = df["fuel_type"].str.lower()

cat_cols = df.select_dtypes(include = ["object" , "string"]).columns
df = pd.get_dummies(df , columns = cat_cols , drop_first = True , dtype = int)

x = df.drop("price" , axis = 1)
y = df["price"]

X_train , X_test , y_train , y_test = train_test_split (x , y , test_size = 0.2 , random_state = 42)
feature_columns = X_train.columns


gbr = GradientBoostingRegressor(n_estimators = 500 , learning_rate = 0.05 , max_depth = 4 , random_state = 42)
gbr.fit(X_train , y_train)
y_pred = gbr.predict(X_test)

joblib.dump(gbr, "CarPrice_model.pkl")
joblib.dump(feature_columns, "CarPrice_Feature_Columns.pkl")

score = r2_score (y_test , y_pred)
# print(score)