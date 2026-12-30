"""
Program: Support, confidence and lift

Problem: Does buying bread make butter more likely? (made-up baskets)
Concept: Association rules.  Difficulty: Beginner
"""
baskets = [{"bread", "butter"}, {"bread", "butter", "milk"}, {"bread"},
           {"milk"}, {"bread", "butter"}]
n = len(baskets)
bread = sum("bread" in b for b in baskets)
butter = sum("butter" in b for b in baskets)
both = sum({"bread", "butter"} <= b for b in baskets)

support = both / n
confidence = both / bread
lift = confidence / (butter / n)   # above 1 means a positive association
print(f"Support={support:.2f} Confidence={confidence:.2f} Lift={lift:.2f}")

# Expected Output:
# Support=0.60 Confidence=0.75 Lift=1.25
