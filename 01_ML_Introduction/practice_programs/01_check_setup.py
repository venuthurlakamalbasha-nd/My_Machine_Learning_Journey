"""
Program: Check the ML setup

Problem: Confirm the required libraries are installed.
Concept: Environment setup.  Difficulty: Beginner
"""
from importlib.metadata import version

for name in ["numpy", "pandas", "matplotlib", "seaborn", "scikit-learn", "scipy", "joblib"]:
    print(f"{name}: {version(name)}")  # raises an error if a package is missing
# Your version numbers may differ from those shown below.

# Expected Output:
# numpy: 2.5.4
# pandas: 3.0.6
# matplotlib: 3.11.2
# seaborn: 0.13.2
# scikit-learn: 1.9.1
# scipy: 1.18.1
# joblib: 1.6.0
