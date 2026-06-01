import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

# ----------------------------
# PAGE CONFIG
# ----------------------------

st.set_page_config(
    page_title="🏦 Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# ----------------------------
# LOAD FILES
# ----------------------------

with open("models/stacking_classifier.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("models/encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

# ----------------------------
# LOAD DATA
# ----------------------------

df = pd.read_csv(
    "data/train_u6lujuX_CVtuZ9i.csv"
)

df.drop(
    "Loan_ID",
    axis=1,
    inplace=True
)

df.fillna(
    df.mode().iloc[0],
    inplace=True
)

for col in [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status"
]:

    df[col] = encoders[col].transform(
        df[col]
    )

# ----------------------------
# FEATURES
# ----------------------------

x = df.drop(
    "Loan_Status",
    axis=1
)

y = df["Loan_Status"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

x_train_scaled = scaler.transform(
    x_train
)

x_test_scaled = scaler.transform(
    x_test
)

# ----------------------------
# BASE MODELS
# ----------------------------

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42
)

dt = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

knn = KNeighborsClassifier(
    n_neighbors=5
)

rf.fit(
    x_train_scaled,
    y_train
)

dt.fit(
    x_train_scaled,
    y_train
)

knn.fit(
    x_train_scaled,
    y_train
)

rf_acc = accuracy_score(
    y_test,
    rf.predict(x_test_scaled)
)

dt_acc = accuracy_score(
    y_test,
    dt.predict(x_test_scaled)
)

knn_acc = accuracy_score(
    y_test,
    knn.predict(x_test_scaled)
)

# ----------------------------
# STACKING METRICS
# ----------------------------

y_pred = model.predict(
    x_test_scaled
)

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

# ----------------------------
# HEADER
# ----------------------------

st.title(
    "🏦 Loan Approval Prediction using Stacking Classifier"
)

st.markdown(
"""
### 🤖 Ensemble Learning Project

**Base Learners**
- 🌳 Random Forest
- 🌲 Decision Tree
- 🎯 KNN

**Meta Learner**
- 📈 Logistic Regression
"""
)

# ----------------------------
# PERFORMANCE
# ----------------------------

st.subheader(
    "📊 Model Performance Dashboard"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "🎯 Accuracy",
    f"{accuracy:.3f}"
)

c2.metric(
    "✅ Precision",
    f"{precision:.3f}"
)

c3.metric(
    "🔄 Recall",
    f"{recall:.3f}"
)

c4.metric(
    "🏆 F1 Score",
    f"{f1:.3f}"
)

# ----------------------------
# HYPERPARAMETERS
# ----------------------------

st.subheader(
    "⚙️ Model Hyperparameters"
)

st.info(
"""
🌳 Random Forest
- n_estimators = 200
- max_depth = 8

🌲 Decision Tree
- max_depth = 5

🎯 KNN
- n_neighbors = 5

📈 Logistic Regression
- max_iter = 1000
"""
)

# ----------------------------
# MODEL COMPARISON
# ----------------------------

st.subheader(
    "📈 Base Learners vs Stacking"
)

fig1, ax1 = plt.subplots(
    figsize=(5,3)
)

models = [
    "Random Forest",
    "Decision Tree",
    "KNN",
    "Stacking"
]

scores = [
    rf_acc,
    dt_acc,
    knn_acc,
    accuracy
]

bars = ax1.bar(
    models,
    scores
)

for bar in bars:

    yval = bar.get_height()

    ax1.text(
        bar.get_x()+0.15,
        yval+0.01,
        round(yval,3)
    )

ax1.set_ylabel("Accuracy")

st.pyplot(fig1)

# ----------------------------
# FEATURE IMPORTANCE
# ----------------------------

st.subheader(
    "🔥 Top Important Features"
)

feature_importance = pd.DataFrame({

    "Feature": x.columns,
    "Importance": rf.feature_importances_

})

feature_importance = (
    feature_importance
    .sort_values(
        by="Importance",
        ascending=False
    )
    .head(10)
)

fig2, ax2 = plt.subplots(
    figsize=(6,4)
)

ax2.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

ax2.invert_yaxis()

st.pyplot(fig2)

# ----------------------------
# CONFUSION MATRIX
# ----------------------------

st.subheader(
    "🎯 Confusion Matrix"
)

fig3, ax3 = plt.subplots(
    figsize=(4,4)
)

cm = confusion_matrix(
    y_test,
    y_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Rejected",
        "Approved"
    ]
)

disp.plot(ax=ax3)

st.pyplot(fig3)

# ----------------------------
# PIE CHART
# ----------------------------

st.subheader(
    "🥧 Loan Approval Distribution"
)

fig4, ax4 = plt.subplots(
    figsize=(4,4)
)

y.value_counts().plot.pie(
    autopct="%1.1f%%",
    ax=ax4
)

st.pyplot(fig4)

# ----------------------------
# CORRELATION HEATMAP
# ----------------------------

st.subheader(
    "📉 Correlation Heatmap"
)

fig5, ax5 = plt.subplots(
    figsize=(6,4)
)

sns.heatmap(
    x.corr(),
    cmap="coolwarm",
    ax=ax5,
    annot=False
)

st.pyplot(fig5)

# ----------------------------
# STACKING ARCHITECTURE
# ----------------------------

st.subheader(
    "🧠 Stacking Architecture"
)

st.info(
"""
🌳 Random Forest
        ↓
🌲 Decision Tree
        ↓
🎯 KNN
        ↓
📈 Logistic Regression
        ↓
🏦 Loan Approval Prediction
"""
)

# ----------------------------
# INPUT FORM
# ----------------------------

st.subheader(
    "👤 Applicant Information"
)

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male","Female"]
    )

    married = st.selectbox(
        "Married",
        ["Yes","No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["0","1","2","3+"]
    )

    education = st.selectbox(
        "Education",
        ["Graduate","Not Graduate"]
    )

    self_emp = st.selectbox(
        "Self Employed",
        ["Yes","No"]
    )

with col2:

    app_income = st.number_input(
        "Applicant Income",
        value=5000
    )

    co_income = st.number_input(
        "Coapplicant Income",
        value=0
    )

    loan_amount = st.number_input(
        "Loan Amount",
        value=120
    )

    loan_term = st.number_input(
        "Loan Term",
        value=360
    )

    credit_history = st.selectbox(
        "Credit History",
        [0.0,1.0]
    )

    property_area = st.selectbox(
        "Property Area",
        [
            "Urban",
            "Rural",
            "Semiurban"
        ]
    )

# ----------------------------
# PREDICT
# ----------------------------

if st.button(
    "🚀 Predict Loan Status"
):

    input_df = pd.DataFrame([[
        encoders["Gender"].transform([gender])[0],
        encoders["Married"].transform([married])[0],
        encoders["Dependents"].transform([dependents])[0],
        encoders["Education"].transform([education])[0],
        encoders["Self_Employed"].transform([self_emp])[0],
        app_income,
        co_income,
        loan_amount,
        loan_term,
        credit_history,
        encoders["Property_Area"].transform([property_area])[0]
    ]], columns=x.columns)

    scaled_input = scaler.transform(
        input_df
    )

    prediction = model.predict(
        scaled_input
    )[0]

    probability = model.predict_proba(
        scaled_input
    )[0]

    if prediction == 1:

        st.balloons()

        st.success(
            "🎉 Congratulations! Loan Approved"
        )

    else:

        st.error(
            "❌ Loan Rejected"
        )

    st.subheader(
        "📊 Approval Probability"
    )

    fig6, ax6 = plt.subplots(
    figsize=(4,3)
)

    ax6.bar(
        [
            "Rejected ❌",
            "Approved ✅"
        ],
        probability
    )

    st.pyplot(fig6)