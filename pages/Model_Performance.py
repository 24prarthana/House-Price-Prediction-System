import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

st.set_page_config(page_title="Model Performance", layout="wide")

st.title("🤖 Model Performance Comparison")

# Load Data
df = pd.read_csv("USA_Housing.csv")

X = df.drop(["Price", "Address"], axis=1)
y = df["Price"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    results.append(
        [name, mae, rmse, r2]
    )

results_df = pd.DataFrame(
    results,
    columns=["Model", "MAE", "RMSE", "R2 Score"]
)

# Table
st.subheader("Evaluation Results")
st.dataframe(
    results_df.sort_values(
        by="R2 Score",
        ascending=False
    ),
    use_container_width=True
)

# R2 Comparison
st.subheader("R² Score Comparison")

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=results_df,
    x="R2 Score",
    y="Model",
    palette="viridis",
    ax=ax
)

st.pyplot(fig)

# MAE Comparison
st.subheader("MAE Comparison")

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=results_df,
    x="MAE",
    y="Model",
    palette="magma",
    ax=ax
)

st.pyplot(fig)