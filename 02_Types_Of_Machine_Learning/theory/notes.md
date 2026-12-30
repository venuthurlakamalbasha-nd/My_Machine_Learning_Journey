# Types of Machine Learning

| Type | Definition and purpose | Working process | Applications | Advantage | Limitation |
|---|---|---|---|---|---|
| Supervised | Learn from labelled data to predict | inputs + labels → fit → predict | Price, spam | Easy to measure | Needs labels |
| Unsupervised | Find structure in unlabelled data | inputs → find groups/patterns | Segmentation | No labels needed | Harder to judge |
| Semi-supervised | Few labels, many unlabelled | learn from labels → pseudo-label → repeat | Photo tagging | Saves labelling cost | Wrong pseudo-labels spread |
| Reinforcement | Learn actions from rewards | observe → act → reward → update | Games, robotics | Handles sequences of decisions | Needs many trials |

## Tasks
- **Classification:** predict a category (pass/fail).
- **Regression:** predict a number (house price).
- **Clustering:** group similar items (customer segments).
- **Association:** find items that occur together (bread → butter).
- **Dimensionality reduction:** keep most information in fewer columns (PCA).

## Formulas
- K-Means minimises `Σ ||point − its cluster centre||²` (tight clusters).
- Q-learning: `Q ← Q + α [r + γ max Q(next) − Q]`
  α = learning rate, r = reward, γ = how much future reward matters.
- Association confidence: `confidence(A→B) = count(A and B) / count(A)`.

## Common mistakes
- Calling clustering "classification".
- Assuming clusters are automatically meaningful.
- Using logistic regression for numeric targets (despite its name, it classifies).

## Interview questions
1. **Classification vs regression?** Category vs continuous number.
2. **Clustering vs classification?** Clustering has no labels.
3. **Why semi-supervised?** Labels are expensive, raw data is cheap.
4. **What are agent and reward?** The decision maker and its feedback score.
5. **Exploration vs exploitation?** Trying new actions vs using the best known one.

## Practice exercises
1. Name the type: fraud labels available; grouping news; training a game bot.
2. Run example 2 with 2 and 4 clusters and compare inertia.
3. In example 3, keep 20% of labels instead of 10%.
4. In example 4, set epsilon to 0 and explain the result.
5. Calculate confidence for milk → bread in five baskets you invent.
