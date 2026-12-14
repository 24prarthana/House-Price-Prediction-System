import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# -----------------------------
# Load Files
# -----------------------------
model = pickle.load(open("house_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
df = pd.read_csv("USA_Housing.csv")

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("🏠 HousePredict ML")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Predict Price"]
)

# -----------------------------
# Dashboard Page
# -----------------------------
if page == "Dashboard":

    st.title("🏠 House Price Prediction Dashboard")
    st.markdown("Machine Learning Powered Real Estate Analytics")

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Houses",
            f"{len(df):,}"
        )

    with col2:
        st.metric(
            "Average Price",
            f"${df['Price'].mean():,.0f}"
        )

    with col3:
        st.metric(
            "Highest Price",
            f"${df['Price'].max():,.0f}"
        )

    with col4:
        st.metric(
            "Average Income",
            f"${df['Avg. Area Income'].mean():,.0f}"
        )

    st.markdown("---")

    col1, col2 = st.columns(2)

    # Price Distribution
    with col1:
        st.subheader("📊 Price Distribution")

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(df["Price"], bins=30, kde=True, ax=ax)
        plt.tight_layout()
        st.pyplot(fig)

    # Correlation Heatmap
    with col2:
        st.subheader("🔥 Correlation Heatmap")

        numeric_df = df.select_dtypes(include="number")

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            cmap="coolwarm",
            ax=ax
        )
        plt.tight_layout()
        st.pyplot(fig)

# -----------------------------
# Prediction Page
# -----------------------------
elif page == "Predict Price":

    st.title("🏡 Predict House Price")

    st.markdown(
        "Enter the property details below and get an instant prediction."
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(
            "Average Area Income",
            min_value=10000.0,
            value=70000.0
        )

        house_age = st.number_input(
            "Average Area House Age",
            min_value=1.0,
            value=6.0
        )

        rooms = st.number_input(
            "Average Area Number of Rooms",
            min_value=1.0,
            value=7.0
        )

    with col2:
        bedrooms = st.number_input(
            "Average Area Number of Bedrooms",
            min_value=1.0,
            value=4.0
        )

        population = st.number_input(
            "Area Population",
            min_value=1000.0,
            value=35000.0
        )

    st.markdown("")

    if st.button("🔮 Predict House Price"):

        features = np.array([
            [
                income,
                house_age,
                rooms,
                bedrooms,
                population
            ]
        ])

        scaled_data = scaler.transform(features)

        prediction = model.predict(scaled_data)

        predicted_price = prediction[0]

        st.success(
            f"🏠 Predicted House Price: ${predicted_price:,.2f}"
        )

        if predicted_price >= 1800000:
            st.info("💎 Premium Property")

        elif predicted_price >= 1200000:
            st.info("⭐ Mid-Range Property")

        else:
            st.info("🏡 Budget Friendly Property")