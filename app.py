import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Page Config
st.set_page_config(page_title="Bank Churn Prediction", page_icon="🏦", layout="centered")

st.title("🏦 Bank Customer Churn Risk Scoring")
st.write("Predict the likelihood of a customer leaving the bank based on key financial & demographic metrics.")

# Sidebar - User Input Features
st.sidebar.header("Customer Profile Settings")

def user_input_features():
    credit_score = st.sidebar.slider("Credit Score", 300, 850, 650)
    age = st.sidebar.slider("Age", 18, 90, 40)
    tenure = st.sidebar.slider("Tenure (Years with Bank)", 0, 10, 5)
    balance = st.sidebar.number_input("Account Balance ($)", min_value=0.0, value=50000.0, step=1000.0)
    num_products = st.sidebar.selectbox("Number of Products", [1, 2, 3, 4], index=0)
    has_crcard = st.sidebar.radio("Has Credit Card?", ["Yes", "No"])
    is_active = st.sidebar.radio("Is Active Member?", ["Yes", "No"])
    estimated_salary = st.sidebar.number_input("Estimated Salary ($)", min_value=0.0, value=75000.0, step=1000.0)

    data = {
        'CreditScore': credit_score,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': 1 if has_crcard == "Yes" else 0,
        'IsActiveMember': 1 if is_active == "Yes" else 0,
        'EstimatedSalary': estimated_salary
    }
    return pd.DataFrame(data, index=[0])

df = user_input_features()

# Display Customer Inputs
st.subheader("Selected Customer Parameters")
st.dataframe(df)

# Mock Model Training (Baseline Machine Learning Model)
@st.cache_resource
def train_dummy_model():
    # Synthetic dataset for baseline functionality
    np.random.seed(42)
    X_dummy = np.random.rand(100, 8)
    X_dummy[:, 0] *= 550; X_dummy[:, 0] += 300  # CreditScore
    X_dummy[:, 1] *= 72;  X_dummy[:, 1] += 18   # Age
    X_dummy[:, 2] *= 10                         # Tenure
    X_dummy[:, 3] *= 200000                     # Balance
    X_dummy[:, 4] = np.random.choice([1,2,3,4], 100) # NumProducts
    X_dummy[:, 5] = np.random.choice([0,1], 100)      # HasCrCard
    X_dummy[:, 6] = np.random.choice([0,1], 100)      # IsActiveMember
    X_dummy[:, 7] *= 150000                     # EstimatedSalary
    
    # Custom churn rule for synthetic ground truth
    y_dummy = (X_dummy[:, 1] > 45).astype(int)
    
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_dummy, y_dummy)
    return clf

model = train_dummy_model()

# Prediction
if st.button("Calculate Churn Risk"):
    prediction_proba = model.predict_proba(df)[0][1]
    risk_score = round(prediction_proba * 100, 2)
    
    st.markdown("---")
    st.subheader("Assessment Results")
    
    if risk_score > 65:
        st.error(f"⚠️ **High Churn Risk:** {risk_score}% probability")
        st.write("Recommended Action: Issue retention incentive / proactive account outreach.")
    elif risk_score > 35:
        st.warning(f"⚡ **Medium Churn Risk:** {risk_score}% probability")
        st.write("Recommended Action: Monitor engagement over the next 30 days.")
    else:
        st.success(f"✅ **Low Churn Risk:** {risk_score}% probability")
        st.write("Recommended Action: Standard engagement workflow.")
