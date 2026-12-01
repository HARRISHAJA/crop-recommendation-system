
# main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

class PredictRequest(BaseModel):
    N: int
    P: int
    K: int
    temperature: float
    humidity: float
    ph: float
    rainfall: float

app = FastAPI(title="Crop Recommendation API")

# Allow calls from your React dev server (and local tools). Use "*" only for testing.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model (must be in same folder)
PACK = joblib.load("crop_model.joblib")
MODEL = PACK["model"]
FEATS = PACK["feature_names"]

@app.get("/")
def home():
    return {"message": "Crop Recommendation API is working!"}

@app.post("/predict")
def predict(req: PredictRequest):
    x = np.array([[req.N, req.P, req.K, req.temperature, req.humidity, req.ph, req.rainfall]])
    pred = MODEL.predict(x)[0]
    proba = MODEL.predict_proba(x)[0]
    conf = float(np.max(proba))
    return {"crop": pred, "confidence": round(conf, 3), "used_features": FEATS}
