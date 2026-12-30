# 14. Model Deployment Basics

Making a trained model usable by other people or programs.

**Why use it:** A model in a notebook helps no one.

**Applications:** Web apps, APIs, batch jobs.

## How it works
Train and save → load once → validate input → predict → return result. An **API** receives a request (often JSON over HTTP) and sends a response.

## Formulas and intuition
Flask: small and flexible. FastAPI: typed input validation and automatic docs. Streamlit: quick interactive UI.

```bash
pip install flask fastapi uvicorn streamlit
python 14_Model_Deployment/examples/01_train_and_predict.py
flask --app 14_Model_Deployment/examples/flask_app run
uvicorn fastapi_app:app --app-dir 14_Model_Deployment/examples
streamlit run 14_Model_Deployment/examples/streamlit_app.py
```
Test Flask: `curl -X POST localhost:5000/predict -H 'Content-Type: application/json' -d '{"features":[5.1,3.5,1.4,0.2]}'`


## Common mistakes
- Reloading the model on every request.
- No input validation.
- Running the development server in production.

## Interview questions
1. **GET vs POST?** Read data vs send data to be processed.
2. **What to monitor?** Errors, latency, input drift and accuracy.

## Practice exercises
1. Return probabilities.
2. Add range checks.
3. Add a health endpoint.
