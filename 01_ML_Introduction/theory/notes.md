# Introduction to Machine Learning

## Key terms
| Term | Simple definition | Example |
|---|---|---|
| Artificial Intelligence (AI) | Machines doing tasks that need human-like intelligence | Chess program |
| Machine Learning (ML) | AI that learns patterns from data | Spam filter |
| Deep Learning (DL) | ML using neural networks with many layers | Face recognition |
| Data Science | Getting insights and decisions from data (statistics, ML, communication) | Sales analysis |

DL is a part of ML, and ML is a part of AI. Data Science overlaps with all three but is not inside them.

## Traditional programming vs ML
- Traditional: **rules + data → answers**
- ML: **data + answers → rules (the model)**

## Why use ML?
Some rules are too many or too complex to write by hand, and they change over time.

## Applications
Recommendations, fraud detection, demand forecasting, medical image support, speech-to-text.

## Types of ML
Supervised, unsupervised, semi-supervised and reinforcement learning (see module 02).

## Workflow and lifecycle
Problem → data → cleaning → EDA → features → split → train → evaluate → tune → deploy → monitor.
It is a loop: poor evaluation or changing data sends you back to earlier steps.

## How learning works (intuition)
A model has adjustable numbers. Training picks the values that make the error smallest.
For a line `y = m*x + c`: `m` is the slope, `c` is the value of y when x is 0.
Mean Squared Error `MSE = (1/n) Σ (actual − predicted)²` is the average squared mistake.

## Setup
1. Install Python 3.12 or newer.
2. `python -m venv .venv`, then activate it (`source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows).
3. `pip install -r requirements.txt`
4. VS Code: install the Python and Jupyter extensions, then select the `.venv` interpreter.
5. Classic notebook: `pip install notebook`, then `jupyter notebook`.

## Common mistakes
- Using ML when a simple rule is enough.
- Judging a model on the same data it learned from.
- Thinking more complex always means better.

## Interview questions
1. **AI vs ML?** AI is the broad goal; ML is one way to reach it, by learning from data.
2. **What is a model?** The learned pattern that turns inputs into predictions.
3. **Feature vs target?** A feature is an input; the target is what you predict.
4. **Training vs inference?** Training learns from data; inference predicts on new data.
5. **When not to use ML?** When rules are clear, data is scarce, or errors cannot be tolerated.

## Practice exercises
1. List five apps you use and the ML task in each.
2. Write a rule-based spam check, then describe where it fails.
3. Classify each as AI, ML or DL: thermostat rules, price predictor, image captioner.
4. In example 1, change the training data to `y = 3x + 5` and predict for 10.
5. Draw the ML lifecycle for a food delivery time predictor.
