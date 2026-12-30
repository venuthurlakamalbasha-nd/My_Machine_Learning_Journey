# Diabetes Prediction

**Educational project only. It is not a medical diagnostic tool.**

## Problem
Classify diabetes status from measurements.

## Dataset
Pima Indians Diabetes, fetched from OpenML (`diabetes`, version 1) on first run; internet required. It can also be supplied as `data.csv` with a `class` column (`tested_positive` / `tested_negative`).

## Run (from repository root)
```bash
pip install -r 16_ML_Projects/diabetes_prediction/requirements.txt
python 16_ML_Projects/diabetes_prediction/main.py
```

## Explanation
The script explores the data, preprocesses inside a pipeline, compares models with cross-validation and evaluates on held-out data.

## Results
Not included: run `main.py` to produce them. The code was checked only with random stand-in data, not the real dataset.

## Limitations
Small dataset from a specific population (adult women of Pima heritage). Zeros in some columns mean missing. Do not use for any health decision.
