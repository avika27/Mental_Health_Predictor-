import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mental Health Predictor", page_icon="🧠")

@st.cache_resource
def load_model():
    return joblib.load("Mental Health Model.pkl")

model = load_model()
top_countries = ["India", "USA", "Canada", "Australia", "UK", "Germany", "Mexico", "Turkey", "France"]
countries = sorted(pd.read_csv("Student Social Media And Mental Health Impact.csv")["Country"].unique())

st.title("🧠 Student Mental Health Predictor")

c1, c2 = st.columns(2)
age = c1.number_input("Age", 10, 100, 21)
gender = c2.selectbox("Gender", ["Male", "Female"])
country = c1.selectbox("Country", countries)
level = c2.selectbox("Academic Level", ["High School", "Under graduate", "Graduate"])
platform = c1.selectbox("Most Used Platform", ["Instagram", "Facebook", "Linkedin", "Snapchat", "Youtube", "Twitter"])
purpose = c2.selectbox("Purpose of Use", ["Networking", "Education", "News", "Entertainment"])
usage = c1.number_input("Avg Daily Usage (hours)", 0.0, 24.0, 4.0, 0.1)
unlocks = c2.number_input("Daily Unlocks", 0, 1000, 50)
study = c1.number_input("Study Hours", 0.0, 24.0, 4.0, 0.1)
activity = c2.number_input("Physical Activity (hours)", 0.0, 24.0, 1.0, 0.1)
sleep = c1.number_input("Sleep Hours Per Night", 0.0, 24.0, 7.0, 0.1)
stress = c2.selectbox("Stress Level", ["Low", "Medium", "High", "VeryHigh"])

if st.button("Predict Score", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "Age": age, "Gender": gender, "Country": country, "Academic_Level": level,
        "Most_Used_Platform": platform, "Purpose_Of_Use": purpose,
        "Avg_Daily_Usage_Hours": usage, "Daily_Unlocks": unlocks, "Study_Hours": study,
        "Physical_Activity_Hours": activity, "Sleep_Hours_Per_Night": sleep,
        "Stress_Level": stress,
        "Grouped_countries": country if country in top_countries else "Other",
    }])
    score = round(float(model.predict(row)[0]), 2)
    st.metric("Predicted Mental Health Score", score)