"""
Coding question: metrics

Definition:
Precision, recall and F1 by hand.

Purpose:
A common interview task.
"""
def scores(actual, predicted):
    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return round(precision, 3), round(recall, 3), round(f1, 3)

print(scores([1, 1, 1, 0, 0], [1, 0, 1, 1, 0]))

# Expected Output:
# (0.667, 0.667, 0.667)
