import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.impute import SimpleImputer

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import StackingClassifier

# Load Dataset
df = pd.read_csv("../data/train_u6lujuX_CVtuZ9i.csv")

# Drop Loan ID
df.drop("Loan_ID", axis=1, inplace=True)

# Missing Values
cat_cols = [
    "Gender",
    "Married",
    "Dependents",
    "Self_Employed",
    "Education",
    "Property_Area"
]

num_cols = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

cat_imputer = SimpleImputer(strategy="most_frequent")
num_imputer = SimpleImputer(strategy="median")

df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])
df[num_cols] = num_imputer.fit_transform(df[num_cols])

# Encode
encoders = {}

for col in cat_cols + ["Loan_Status"]:

    le = LabelEncoder()

    df[col] = le.fit_transform(df[col])

    encoders[col] = le

# Features and Target
x = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# Split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale
scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)

# Base Learners
base_models = [

    (
        "rf",
        RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=42
        )
    ),

    (
        "dt",
        DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        )
    ),

    (
        "knn",
        KNeighborsClassifier(
            n_neighbors=5
        )
    )
]

# Meta Learner
meta_model = LogisticRegression(
    max_iter=1000
)

# Stacking Classifier
model = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model
)

# Train
model.fit(x_train, y_train)

# Save Model
with open("../models/stacking_classifier.pkl", "wb") as f:
    pickle.dump(model, f)

# Save Scaler
with open("../models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Save Encoders
with open("../models/encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

print("Model Saved Successfully")