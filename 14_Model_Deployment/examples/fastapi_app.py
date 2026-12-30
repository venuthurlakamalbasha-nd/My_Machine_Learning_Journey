"""
FastAPI prediction API

Definition:
Typed HTTP endpoint.

Purpose:
POST /predict; docs at /docs.
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field
from predictor import predict

app = FastAPI()

class Flower(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)

@app.post("/predict")
def predict_route(flower: Flower):
    return {"species": predict(list(flower.model_dump().values()))}
