import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="EDA", layout="wide")

df = pd.read_csv("USA_Housing.csv")

st.title("📊 Exploratory Data Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Price Distribution")

    fig, ax = plt.subplots(figsize=(8,5))
    sns.histplot(df["Price"], kde=True, ax=ax)
    st.pyplot(fig)

with col2:
    st.subheader("Income vs Price")

    fig, ax = plt.subplots(figsize=(8,5))
    sns.scatterplot(
        x="Avg. Area Income",
        y="Price",
        data=df,
        ax=ax
    )
    st.pyplot(fig)

col3, col4 = st.columns(2)

with col3:
    st.subheader("Rooms vs Price")

    fig, ax = plt.subplots(figsize=(8,5))
    sns.scatterplot(
        x="Avg. Area Number of Rooms",
        y="Price",
        data=df,
        ax=ax
    )
    st.pyplot(fig)

with col4:
    st.subheader("Population vs Price")

    fig, ax = plt.subplots(figsize=(8,5))
    sns.scatterplot(
        x="Area Population",
        y="Price",
        data=df,
        ax=ax
    )
    st.pyplot(fig)

st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(10,6))

sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)