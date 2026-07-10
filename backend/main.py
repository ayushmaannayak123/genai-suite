from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib

# Initialize the app
app = FastAPI(title="Titanic Survival Prediction API")

# Enable CORS for the Vanilla JS frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load your trained model
try:
    model = joblib.load("random_forest_model.pkl")
except Exception as e:
    print(f"Warning: Model not found. We need to train and save the model! Error: {e}")

# 2. Define expected data structure
class PassengerData(BaseModel):
    Pclass: int
    Sex: int  
    Age: float
    SibSp: int
    Parch: int
    Fare: float
    Embarked: int 

# 3. The Prediction Endpoint
@app.post("/predict")
def predict_survival(passenger: PassengerData):
    try:
        # Convert JSON to DataFrame
        input_data = pd.DataFrame([passenger.dict()])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0].tolist()

        # Simulated SHAP explanation mapping
        explanation = {
            "top_positive_feature": "Sex" if passenger.Sex == 1 else "None",
            "top_negative_feature": "Pclass" if passenger.Pclass == 3 else "None"
        }

        return {
            "status": "success",
            "prediction": int(prediction),
            "survived": bool(prediction == 1),
            "confidence_scores": {
                "perished": round(probability[0], 2),
                "survived": round(probability[1], 2)
            },
            "explanation": explanation
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health check
@app.get("/")
def read_root():
    return {"message": "Titanic Prediction API is live and running."}