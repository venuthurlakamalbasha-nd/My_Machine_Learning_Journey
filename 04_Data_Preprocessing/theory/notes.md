# Data Preprocessing

**Definition:** turning raw data into a clean, numeric form a model can use.
**Why:** bad input gives bad predictions. **Used in:** banking, healthcare, retail, any real data.
**Flow:** inspect → safe cleaning → split → fit transforms on train → apply to train and test.

## Cleaning
| Problem | Options |
|---|---|
| Missing values | drop; median (numbers); most frequent (categories); add a "was missing" flag |
| Duplicates | `drop_duplicates()` after checking they are real duplicates |
| Outliers | investigate first; keep, correct, cap or remove |
| Inconsistent data | trim spaces, fix case, validate ranges |

**IQR rule:** `IQR = Q3 − Q1`. Values below `Q1 − 1.5×IQR` or above `Q3 + 1.5×IQR` are *possible* outliers.

## Encoding
| Method | Use when |
|---|---|
| One-Hot | no order (city) |
| Ordinal | real order (Low < Medium < High) |
| Label | encoding the **target** `y` |

## Scaling
| Scaler | Formula | Note |
|---|---|---|
| MinMax (normalization) | `(x − min)/(max − min)` | 0 to 1 on training data; sensitive to outliers |
| Standard (standardization) | `(x − mean)/std` | mean 0, std 1 on training data |
| Robust | `(x − median)/IQR` | less affected by outliers |

Scaling matters for KNN, SVM, K-Means, PCA and regularised or gradient-based models. Trees usually do not need it.

## Split and leakage
Test data acts as future data. Call `fit_transform` on train and only `transform` on test.

## Common mistakes
Filling missing values using the whole dataset, label encoding unordered input features, deleting every outlier.

## Interview questions
1. **Median or mean for imputing?** Median when data is skewed or has outliers.
2. **fit vs transform?** fit learns values; transform applies them.
3. **Why `handle_unknown="ignore"`?** New categories will not crash prediction.
4. **Normalization vs standardization?** Fixed range vs mean 0 and std 1.
5. **What is the dummy variable trap?** One-hot columns that are fully dependent; it matters for unregularised linear models.

## Practice exercises
1. Impute `attendance` with the mean and compare it with the median.
2. One-hot encode `interest` and count the new columns.
3. Add the value 1000 to the scaling data and compare the three scalers.
4. Flag outliers using a z-score above 3.
5. Find one more possible source of leakage in a project you know.
