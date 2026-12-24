from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor

DATA = Path(__file__).parent / "Salary_Data.csv"
EDUCATION = ["High School", "Bachelor's", "Master's", "PhD"]
EDU_NAMES = {"Bachelor's Degree": "Bachelor's", "Master's Degree": "Master's", "phD": "PhD"}


def add_features(data):
    data = data.copy()
    data["Experience Group"] = pd.cut(
        data["Years of Experience"], bins=[-1, 2, 5, 10, 20, 60],
        labels=["Entry", "Junior", "Mid", "Senior", "Expert"]).astype(str)
    title = data["Job Title"].str.lower()
    data["Seniority"] = np.select(
        [title.str.contains("junior"), title.str.contains("director|chief|vp|ceo"),
         title.str.contains("senior|manager|principal|lead")],
        [0, 3, 2], default=1)
    return data


@st.cache_resource(show_spinner="Training the model (first run only)")
def train():
    clean = pd.read_csv(DATA).dropna()
    clean["Education Level"] = clean["Education Level"].replace(EDU_NAMES)
    clean["Job Title"] = clean["Job Title"].str.strip()
    clean = clean[clean["Salary"] >= 10000].drop_duplicates().reset_index(drop=True)
    clean = add_features(clean)

    X, y = clean.drop(columns="Salary"), clean["Salary"]
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    prep = ColumnTransformer([
        ("edu", OrdinalEncoder(categories=[EDUCATION]), ["Education Level"]),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                              sparse_output=False), ["Gender", "Job Title", "Experience Group"]),
        ("num", "passthrough", ["Age", "Years of Experience", "Seniority"]),
    ])
    model = Pipeline([
        ("prep", prep),
        ("scale", StandardScaler()),
        ("model", XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.1, random_state=42)),
    ]).fit(x_train, y_train)

    pred = model.predict(x_test)
    scores = {"R²": r2_score(y_test, pred),
              "MAE": mean_absolute_error(y_test, pred),
              "RMSE": np.sqrt(mean_squared_error(y_test, pred))}
    return model, scores, clean


st.set_page_config(page_title="Salary predictor")
st.title("Salary predictor")

if not DATA.exists():
    st.error("Salary_Data.csv is missing. Put it in the same folder as app.py.")
    st.stop()

model, scores, data = train()

with st.form("profile"):
    left, right = st.columns(2)
    job = left.selectbox("Job title", sorted(data["Job Title"].unique()))
    education = right.selectbox("Education level", EDUCATION, index=1)
    age = left.number_input("Age", 18, 65, 30)
    experience = right.number_input("Years of experience", 0.0, 45.0, 5.0, step=0.5)
    gender = left.selectbox("Gender", sorted(data["Gender"].unique()))
    submitted = st.form_submit_button("Predict salary", type="primary")

if submitted:
    if experience > age - 16:
        st.error("Years of experience is too high for this age. Check both values.")
    else:
        row = add_features(pd.DataFrame([{
            "Age": age, "Gender": gender, "Education Level": education,
            "Job Title": job, "Years of Experience": experience}]))
        st.metric("Predicted annual salary", f"{model.predict(row)[0]:,.0f}")
        st.caption(f"Typical error on test data is about {scores['MAE']:,.0f}.")

with st.expander("Model performance"):
    for col, (name, value) in zip(st.columns(3), scores.items()):
        col.metric(name, f"{value:.3f}" if name == "R²" else f"{value:,.0f}")
    st.caption(f"XGBoost, tested on 20% of {len(data):,} unique rows.")