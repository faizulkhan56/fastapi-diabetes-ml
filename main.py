from fastapi import FastAPI
from pydantic import BaseModel, Field
import pickle
import pandas as pd
import os
from pathlib import Path
from typing import Literal

# Path to the trained model file
MODEL_PATH = Path(os.getenv("MODEL_PATH", "diabetes_model.pkl"))

app = FastAPI(
    title="Diabetes Prediction API",
    description="Serve a trained RandomForest model using FastAPI.",
    version="1.0.0",
)

# Load the trained model at startup
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {MODEL_PATH}. "
        "Train the model first by running: python model.py"
    )

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


class DiabetesInput(BaseModel):
    Pregnancies: int = Field(..., ge=0, description="Number of pregnancies")
    Glucose: float = Field(..., ge=0, description="Plasma glucose concentration")
    BloodPressure: float = Field(..., ge=0, description="Diastolic blood pressure (mm Hg)")
    SkinThickness: float = Field(..., ge=0, description="Triceps skin fold thickness (mm)")
    Insulin: float = Field(..., ge=0, description="2-Hour serum insulin (mu U/ml)")
    BMI: float = Field(..., ge=0, description="Body mass index")
    DiabetesPedigreeFunction: float = Field(..., ge=0, description="Diabetes pedigree function")
    Age: int = Field(..., ge=0, description="Age in years")


class PredictionResponse(BaseModel):
    prediction: Literal["diabetic", "non-diabetic"]


@app.get("/", summary="Root endpoint", tags=["health"])
def read_root():
    # Simple healthcheck endpoint to verify that the API is running.
    return {"message": "Welcome to the Diabetes Prediction API"}


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(diabetes: DiabetesInput):
    # Predict whether a patient is diabetic or non-diabetic.
    feature_names = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
    ]

    data = pd.DataFrame(
        [[
            diabetes.Pregnancies,
            diabetes.Glucose,
            diabetes.BloodPressure,
            diabetes.SkinThickness,
            diabetes.Insulin,
            diabetes.BMI,
            diabetes.DiabetesPedigreeFunction,
            diabetes.Age,
        ]],
        columns=feature_names,
    )

    prediction = model.predict(data)[0]
    result = "diabetic" if prediction == 1 else "non-diabetic"

    return PredictionResponse(prediction=result)
