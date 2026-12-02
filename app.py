import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="EV Charging Demand",
    page_icon="⚡",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("ev_model_compressed.joblib")

model = load_model()

# Dashboard title
st.title("EV Charging Station Demand Analysis")
st.subheader("Machine Learning Based Hourly Session Forecasting")
st.markdown("---")

st.header("Hourly EV Charging Demand Prediction")
st.write("Enter the environmental and calendar details below to predict hourly EV charging sessions.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    season = st.selectbox("Season (1: Winter, 2: Spring, 3: Summer, 4: Fall)", [1, 2, 3, 4])
    year = st.selectbox("Year (0: Year 1, 1: Year 2)", [0, 1])
    month = st.slider("Month", 1, 12, 6)
    hour = st.slider("Hour", 0, 23, 18)
    holiday = st.selectbox("Holiday", [0, 1])
    weekday = st.selectbox("Weekday (0=Mon ... 6=Sun)", list(range(7)))

with col2:
    workingday = st.selectbox("Working Day", [0, 1])
    weather = st.selectbox("Weather Situation (1: Clear, 2: Cloudy, 3: Rain/Snow, 4: Storm)", [1, 2, 3, 4])
    temperature = st.slider("Temperature (°C)", -8.0, 40.0, 22.0)
    feels_like = st.slider("Feels Like (°C)", -12.0, 45.0, 23.0)
    humidity = st.slider("Humidity (%)", 15.0, 100.0, 55.0)
    wind_speed = st.slider("Wind Speed (km/h)", 0.0, 65.0, 12.0)

# Prediction
if st.button("Predict Charging Sessions"):
    input_data = pd.DataFrame([[
        season, year, month, hour, holiday,
        weekday, workingday, weather,
        temperature, feels_like, humidity, wind_speed
    ]], columns=[
        "season", "yr", "mnth", "hr", "holiday",
        "weekday", "workingday", "weathersit",
        "temperature_c", "feels_like_c",
        "humidity_percent", "wind_speed_kmh"
    ])

    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Hourly Charging Sessions: {max(0, round(prediction))}")

st.markdown("---")
st.header("Project Information")

c1, c2, c3 = st.columns(3)
c1.metric("Dataset", "EV Charging Network")
c2.metric("Models", "2")
c3.metric("Forecast", "Hourly Sessions")

st.write("Models used: Linear Regression and Random Forest Regression.")

# Historical Demand Analysis
st.markdown("---")
st.header("Historical EV Charging Demand Analysis")

@st.cache_data
def load_data():
    return pd.read_csv("ev_charging_clean.csv")

data = load_data()

# Hourly demand
st.subheader("Average Charging Sessions by Hour")
hourly = data.groupby("hr")["cnt"].mean()
st.line_chart(hourly)

# Monthly demand
st.subheader("Monthly Charging Demand")
monthly = data.groupby("mnth")["cnt"].mean()
st.bar_chart(monthly)

# User type comparison
st.subheader("Subscriber vs Guest Users")
user_data = pd.DataFrame({
    "User Type": ["Subscriber (Registered)", "Guest (Pay-As-You-Go)"],
    "Total Sessions": [
        data["registered"].sum(),
        data["casual"].sum()
    ]
})
st.bar_chart(user_data.set_index("User Type"))

# Weather impact
st.subheader("Weather Impact on Charging Demand")
weather_data = data.groupby("weather_name")["cnt"].mean()
st.bar_chart(weather_data)
