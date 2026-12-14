import streamlit as st

st.set_page_config(
    page_title="Project Information",
    layout="wide"
)

st.title("📋 About Project")

st.markdown("""
## 🏠 House Price Prediction System

This project predicts house prices using Machine Learning.

### Dataset
USA Housing Dataset

### Features

- Avg. Area Income
- Avg. Area House Age
- Avg. Area Number of Rooms
- Avg. Area Number of Bedrooms
- Area Population

### Target

- House Price

### Models Used

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

### Technologies

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn
- Streamlit

### Project Workflow

1. Data Collection
2. Data Cleaning
3. EDA
4. Feature Selection
5. Model Training
6. Model Evaluation
7. Deployment using Streamlit
""")