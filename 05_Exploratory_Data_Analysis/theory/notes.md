# 05. Exploratory Data Analysis

**EDA** means studying a dataset with summaries and plots before modelling.

**Why use it:** It reveals errors, patterns and risks early.

**Applications:** Any data project: sales, health, finance.

## How it works
Shape → types → missing and duplicates → statistics → distributions → relationships → outliers → notes.

## Formulas and intuition
Mean = sum / n. Standard deviation measures spread. Pearson correlation r lies in [-1, 1] and measures *linear* association. IQR = Q3 − Q1.


## Common mistakes
- Treating correlation as causation.
- Reading only the mean for skewed data.
- Using test data to make modelling decisions.

## Interview questions
1. **What does correlation 0 mean?** No linear relationship; a curved one may exist.
2. **Histogram vs box plot?** Shape of a distribution vs median, quartiles and outliers.
3. **How to spot skew?** Long tail; mean pulled away from median.

## Practice exercises
1. Plot another pair of features.
2. Find the most correlated pair.
3. Write three findings about the wine data.
