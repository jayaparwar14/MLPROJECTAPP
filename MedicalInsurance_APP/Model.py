from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
import pandas as pd
import numpy as np
import joblib 

df = pd.read_csv ("C:\\Users\\jayap\\OneDrive\\Desktop\\Medical Insurance Dataset.csv")
# print(df)

# print(df.columns)

df.drop(["policy_id" , "customer_name" , "aadhaar_masked" , "hospital_name" , "policy_start_date" , "claim_date" , "pincode"] , axis = 1 , inplace = True)

# print(df.isnull().sum())
# print(df["annual_income_inr"].head())
# print(df["annual_income_inr"].unique()[:10])
# print(df[df["annual_income_inr"].str.contains ("LPA" , na = False)]["annual_income_inr"].value_counts())

def convert_income (x) :

    if pd.isna(x) :

        return np.nan

    x = str(x).strip() 

    if "LPA" in x :

        return float(
            x.replace("LPA" , "").strip()
        ) * 100000

    return float (x)

df["annual_income_inr"] = (df["annual_income_inr"].apply(convert_income))
# print(df["annual_income_inr"].dtypes)

null_cols = ["annual_income_inr" , "bmi" , "stress_level_score" , "has_diabetes" , "has_hypertension"]

for col in null_cols :

    df[col] = df[col].fillna(df[col].median())

# print(df.isnull().sum())

# print(df.duplicated().sum())

# cat_cols = df.select_dtypes(include = "object").columns

# for cols in cat_cols :
        
#     print(df[cols].value_counts())

df["gender"] = df["gender"].replace({
"female" : "Female" , "F" : "Female" , "Female" : "Female" ,
"Male" : "Male" , "M" : "Male" , "male" : "Male"
})

df["marital_status"] = (df["marital_status"].str.strip().str.title())


def convert_currency (x) :

    if pd.isna(x) :

        return np.nan

    x = str(x)

    x = x.replace("₹" , "")
    x = x.replace("," , "")

    return float(x)

df["hospital_bill_amount"] = (df["hospital_bill_amount"].apply(convert_currency))
df["total_claim_amount"] = (df["total_claim_amount"].apply(convert_currency))

# print(df["hospital_bill_amount"].dtype)
# print(df["total_claim_amount"].dtype)

# print(df["total_claim_amount"].describe())

print(df["family_history_cardiac"].value_counts())

cat_cols = df.select_dtypes(include = ["object" , "string"]).columns
# print(cat_cols)

df = pd.get_dummies(df , columns = cat_cols , drop_first = True , dtype = int)
# print(df.dtypes)

x = df.drop("total_claim_amount" , axis = 1)
y = df["total_claim_amount"]

X_train , X_test , y_train , y_test = train_test_split (x , y , test_size = 0.2 , random_state = 42)
feature_columns = X_train.columns

lr = LinearRegression()
lr.fit(X_train , y_train)
y_pred = lr.predict(X_test)

# joblib.dump(lr , "MedicalInsurance_model.pkl")
# joblib.dump(feature_columns , "MedicalInsurance_Feature_Columns.pkl")

score = r2_score (y_test , y_pred)
# print(score)

