import joblib
from fastapi import FastAPI
import pandas as pd

from pydantic import BaseModel, Field
from typing import Literal
from fastapi.middleware.cors import CORSMiddleware




# We are going to load the model from the Pickle file and use it for prediction
model= joblib.load("Mental Health Model.pkl")


# to link Fastapi with javascript , html and css we have to use CORS 

app= FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"],

)

# This class will validate what the model is predicted for the mental_health_score is according to its format or not 
class PredictionResponse(BaseModel):
    predicted_mental_health_score:float

# Now we are going to make pydantic model  

top_countries=[" Other", "India" ,"USA" ,"Canada", "Australia", "UK","Germany" ,"Mexico","Turkey","France" ]

# this class will check if the input data is in the correct format or not and if it is not in the correct format then it will raise an error

class StudentData(BaseModel):
    # Now we are going to put Validations by using the Field Library

    Age: int = Field(..., ge=10, le=100)
    Gender: Literal["Male", "Female"]  # By using Literal lib we have created the custom 
    Country: str
    Academic_Level: Literal["High School", "Under graduate", "Graduate"]
    Most_Used_Platform: Literal["Instagram", "Facebook", "Linkedin", "Snapchat", "Youtube", "Twitter"]
    Purpose_Of_Use: Literal ["Networking", "Education","News", "Entertainment"]
    Avg_Daily_Usage_Hours: float = Field(..., ge=0, le=24)
    Daily_Unlocks: int = Field(..., ge=0)
    Study_Hours: float = Field(..., ge=0, le=24)
    Physical_Activity_Hours: float = Field(...,ge=0,le=24)
    Sleep_Hours_Per_Night: float =Field(..., ge=0, le=24)
    Stress_Level: Literal["Low", "Medium", "High", "VeryHigh"]
    


# Now we are going to create a FastAPI app and use the model for prediction



@app.post("/predict", response_model=PredictionResponse)
def predict(data:StudentData):  # Here data is our object and StudentData is our class 
    country_group= data.Country if data.Country  in top_countries else "Other"
    

    input_row=pd.DataFrame([{  # Here we are converting the data into a DataFrame
     # Here we are using the model to make prediction
     

      'Age': data.Age, 
      'Gender': data.Gender, 
      'Country' : data.Country,
      'Academic_Level' : data.Academic_Level, 
      'Most_Used_Platform': data.Most_Used_Platform, 
      'Purpose_Of_Use': data.Purpose_Of_Use, 
      'Avg_Daily_Usage_Hours': data.Avg_Daily_Usage_Hours,
      'Daily_Unlocks': data.Daily_Unlocks,
      'Study_Hours': data.Study_Hours,
      'Physical_Activity_Hours': data.Physical_Activity_Hours, 
      'Sleep_Hours_Per_Night': data.Sleep_Hours_Per_Night,
      'Stress_Level': data.Stress_Level, 
      'Grouped_countries': country_group
    }])


    prediction = model.predict(input_row)[0]
    return PredictionResponse(predicted_mental_health_score=round(float(prediction),2))




