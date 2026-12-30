"""
Association Rule Learning

Definition:
Finds items bought together.

Purpose:
Mine pair rules from made-up baskets.
"""
from itertools import permutations

baskets = [{"tea", "sugar"}, {"tea", "sugar", "milk"}, {"coffee", "milk"}, {"tea", "milk"}, {"tea", "sugar"}]
items = sorted(set().union(*baskets))

def support(s):
    return sum(s <= b for b in baskets) / len(baskets)

for a, b in permutations(items, 2):
    both = support({a, b})
    if both >= 0.4 and both / support({a}) >= 0.7:
        conf = both / support({a})
        print(f"{a} -> {b}: support={both:.2f} confidence={conf:.2f} lift={conf / support({b}):.2f}")

# Expected Output:
# sugar -> tea: support=0.60 confidence=1.00 lift=1.25
# tea -> sugar: support=0.60 confidence=0.75 lift=1.25
