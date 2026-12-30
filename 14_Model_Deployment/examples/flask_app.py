"""
Flask prediction API

Definition:
HTTP endpoint for the model.

Purpose:
POST /predict.
"""
from flask import Flask, jsonify, request
from predictor import predict

app = Flask(__name__)

@app.post("/predict")
def predict_route():
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(species=predict(data["features"]))
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Send JSON with 4 positive numbers in 'features'"), 400
