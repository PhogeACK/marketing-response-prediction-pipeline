from fastapi import FastAPI
import pandas as pd
import joblib
from src.feature_engineering import FeatureEngineer
from pydantic import BaseModel
import logging
from fastapi import UploadFile, File
import io
app = FastAPI()

import joblib
from src.config import MODEL_PATH, FE_PATH

model = joblib.load(MODEL_PATH)
fe = joblib.load(FE_PATH)

#configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# load artifacts once
from src.config import MODEL_PATH, FE_PATH

# -----------------------
# Schema (INPUT FORMAT)
# -----------------------
from pydantic import BaseModel, Field


class Customer(BaseModel):
    Year_Birth: int = Field(..., ge=1900, le=2025)
    Income: float = Field(..., gt=0)
    Kidhome: int = Field(..., ge=0, le=5)
    Teenhome: int = Field(..., ge=0, le=5)
    Recency: int = Field(..., ge=0)
    
    MntWines: int = Field(..., ge=0)
    MntFruits: int = Field(..., ge=0)
    MntMeatProducts: int = Field(..., ge=0)
    MntFishProducts: int = Field(..., ge=0)
    MntSweetProducts: int = Field(..., ge=0)
    MntGoldProds: int = Field(..., ge=0)

    NumDealsPurchases: int = Field(..., ge=0)
    NumWebPurchases: int = Field(..., ge=0)
    NumCatalogPurchases: int = Field(..., ge=0)
    NumStorePurchases: int = Field(..., ge=0)
    NumWebVisitsMonth: int = Field(..., ge=0)

    AcceptedCmp3: int = Field(..., ge=0, le=1)
    AcceptedCmp4: int = Field(..., ge=0, le=1)
    AcceptedCmp5: int = Field(..., ge=0, le=1)
    AcceptedCmp1: int = Field(..., ge=0, le=1)
    AcceptedCmp2: int = Field(..., ge=0, le=1)

    Complain: int = Field(..., ge=0, le=1)

    tenure_years: float = Field(..., ge=0)

    Education_ord: int = Field(..., ge=0)
    Marital_Status_encoded: int = Field(..., ge=0)

# -----------------------
# Routes
# -----------------------

@app.get("/")
def home():
    return {"message": "Model is running"}


from typing import List  # add this at the top with imports

@app.post("/predict")
def predict(data: List[Customer]):
    try:
        logger.info(f"Received request with {len(data)} customers")

        df = pd.DataFrame([item.dict() for item in data])

        X = fe.transform(df)

        preds = model.predict(X)
        probs = model.predict_proba(X)[:, 1]

        logger.info(f"Predictions: {preds.tolist()}")
        logger.info(f"Probabilities: {probs.tolist()}")

        return {
            "predictions": preds.tolist(),
            "probabilities": probs.tolist()
        }

    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        return {"error": str(e)}

@app.post("/predict-file")
def predict_file(file: UploadFile = File(...)):
    try:
        logger.info(f"Received file: {file.filename}")

        contents = file.file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))

        X = fe.transform(df)

        preds = model.predict(X)
        probs = model.predict_proba(X)[:, 1]

        logger.info(f"Processed {len(df)} rows")

        return {
            "predictions": preds.tolist(),
            "probabilities": probs.tolist()
        }

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        return {"error": str(e)}