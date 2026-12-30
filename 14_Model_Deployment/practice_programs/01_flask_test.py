"""
Testing the Flask API

Definition:
Calling an endpoint without a server.

Purpose:
Check good and bad input.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from flask_app import app

client = app.test_client()
for body in [{"features": [5.1, 3.5, 1.4, 0.2]}, {"features": [1]}]:
    r = client.post("/predict", json=body)
    print(r.status_code, r.get_json())

# Expected Output:
# 200 {'species': 'setosa'}
# 400 {'error': "Send JSON with 4 positive numbers in 'features'"}
