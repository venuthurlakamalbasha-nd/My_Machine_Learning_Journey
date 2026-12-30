# MY MACHINE LEARNING JOURNEY 🤖

*Learning Machine Learning from Fundamentals to Practical Implementation.*

A beginner-friendly record of my path from ML basics to working models.

> **Status:** all 17 modules written. The diabetes project and optional-library examples need extra downloads or packages (see Validation).

## Learning objectives
Understand ML concepts, prepare data without leakage, train and evaluate models, and build portfolio projects.

## Workflow
Problem → Data → Cleaning → Split → Preprocess → Train → Evaluate → Tune → Save → Deploy

## Algorithms covered
- **Regression:** linear, multiple, polynomial, ridge, lasso, decision tree, random forest, SVR, KNN
- **Classification:** logistic, KNN, decision tree, random forest, SVM, naive Bayes, gradient boosting, AdaBoost, XGBoost
- **Unsupervised:** K-Means, hierarchical, DBSCAN, PCA, association rules

## Technologies
Python, NumPy, Pandas, Matplotlib, Seaborn, SciPy, Scikit-learn, Joblib. Optional: XGBoost, Flask, FastAPI, Streamlit (`requirements-optional.txt`).

## Practice, projects and interviews
- [42 practice programs](15_ML_Practice_Programs/practice_programs/)
- [Four projects](16_ML_Projects/README.md): house price, churn, segmentation, diabetes (educational, not diagnostic)
- [Interview questions](INTERVIEW_QUESTIONS.md)

## Structure
Each module has `README.md`, `theory/`, `examples/` and `practice_programs/`. Data lives in `datasets/`.

## Installation and usage
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python 03_ML_Workflow/examples/01_end_to_end_pipeline.py
```
Use Python 3.12+. Expected outputs are at the end of each program; small differences can occur across library versions.

## Progress
- [x] 01 Introduction
- [x] 02 Types of ML
- [x] 03 Workflow
- [x] 04 Preprocessing
- [x] 05 Exploratory Data Analysis
- [x] 06 Feature Engineering
- [x] 07 Regression
- [x] 08 Classification
- [x] 09 Unsupervised Learning
- [x] 10 Model Evaluation
- [x] 11 Hyperparameter Tuning
- [x] 12 Ensemble Learning
- [x] 13 Scikit-learn
- [x] 14 Deployment
- [x] 15 Practice programs (42)
- [x] 16 Projects: house price, churn, segmentation, diabetes (educational, not diagnostic)
- [x] 17 Interview preparation (see INTERVIEW_QUESTIONS.md)

See [LEARNING_ROADMAP.md](LEARNING_ROADMAP.md) and [INTERVIEW_QUESTIONS.md](INTERVIEW_QUESTIONS.md).

## Future goals
Use more real datasets, add tests and continuous integration, and deploy one model.

## Validation
Programs with an `Expected Output` block were run successfully. The XGBoost, FastAPI and Streamlit files were only syntax-checked. The diabetes code was run only on random stand-in data, not the real dataset, which needs a download.

## License
MIT
