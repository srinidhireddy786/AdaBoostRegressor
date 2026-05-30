import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
st.set_page_config(
    page_title="AdaBoost Regressor",
    page_icon="📈",
    layout="wide"
)

# CSS
st.markdown("""
<style>

.main {
    padding: 2rem;
}

.title {
    text-align:center;
    font-size:42px;
    font-weight:bold;
    margin-bottom:20px;
}

.prediction {
    font-size:28px;
    font-weight:bold;
    text-align:center;
    color:#00cc66;
}

.stButton > button {
    width:100%;
    height:3em;
    font-size:18px;
    font-weight:bold;
    border-radius:10px;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">📈 AdaBoost Regressor House Price Predictor</div>',
    unsafe_allow_html=True
)

# Load Model
model = pickle.load(open("models/adaboost_regressor.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))
housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Target"] = housing.target
st.subheader("Dataset Preview")

st.dataframe(df.head())
st.subheader("House Price Distribution")

fig, ax = plt.subplots(figsize=(8,5))

ax.hist(df["Target"], bins=30)

ax.set_xlabel("House Price")
ax.set_ylabel("Frequency")
ax.set_title("Target Distribution")

st.pyplot(fig)
st.subheader("Median Income vs House Price")

fig, ax = plt.subplots(figsize=(8,5))

ax.scatter(
    df["MedInc"],
    df["Target"]
)

ax.set_xlabel("Median Income")
ax.set_ylabel("House Price")

st.pyplot(fig)
importance_df = pd.DataFrame({
    "Feature": housing.feature_names,
    "Importance": model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)
st.subheader("Feature Importance")

fig, ax = plt.subplots(figsize=(8,5))

ax.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

ax.set_title("Feature Importance")

st.pyplot(fig)
st.subheader("Correlation Heatmap")

corr = df.corr()

fig, ax = plt.subplots(figsize=(8,6))

im = ax.imshow(corr)

ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))

ax.set_xticklabels(
    corr.columns,
    rotation=90
)

ax.set_yticklabels(
    corr.columns
)

fig.colorbar(im)

st.pyplot(fig)


col1, col2 = st.columns(2)

with col1:
    MedInc = st.number_input("Median Income", value=5.0)
    HouseAge = st.number_input("House Age", value=20.0)
    AveRooms = st.number_input("Average Rooms", value=5.0)
    AveBedrms = st.number_input("Average Bedrooms", value=1.0)

with col2:
    Population = st.number_input("Population", value=1000.0)
    AveOccup = st.number_input("Average Occupancy", value=3.0)
    Latitude = st.number_input("Latitude", value=34.0)
    Longitude = st.number_input("Longitude", value=-118.0)

if st.button("Predict House Price"):

    data = np.array([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]])

    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)[0]

    st.markdown(
        f'<div class="prediction">Predicted Price: ${prediction:.2f} Lakhs</div>',
        unsafe_allow_html=True
    )