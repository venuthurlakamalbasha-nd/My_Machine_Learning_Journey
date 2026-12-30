"""
Example: Reinforcement Learning (Q-learning)

Definition: An agent learns actions from rewards.
Purpose: Learn to walk right along 5 cells to reach a goal.
"""
import numpy as np

rng = np.random.default_rng(42)
Q = np.zeros((5, 2))             # rows: cells, columns: 0=left, 1=right
alpha, gamma, epsilon = 0.5, 0.9, 0.2

for episode in range(200):
    state = 0
    while state != 4:
        # explore sometimes (also when both actions look equal)
        if rng.random() < epsilon or Q[state, 0] == Q[state, 1]:
            action = int(rng.integers(2))
        else:
            action = int(Q[state].argmax())
        nxt = max(0, state - 1) if action == 0 else state + 1
        reward = 1 if nxt == 4 else 0
        Q[state, action] += alpha * (reward + gamma * Q[nxt].max() - Q[state, action])
        state = nxt

print("Best action in cells 0-3:", ["left" if a == 0 else "right" for a in Q[:4].argmax(axis=1)])

# Expected Output:
# Best action in cells 0-3: ['right', 'right', 'right', 'right']
