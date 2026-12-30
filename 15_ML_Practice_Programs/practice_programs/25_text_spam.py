"""
Program 25: Tiny text classifier

Definition:
Concept: Text features. Difficulty: Intermediate.

Purpose:
Problem: Tiny text classifier.
"""
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
m = make_pipeline(CountVectorizer(), MultinomialNB())
m.fit(['win cash now','free prize','meeting at noon','see you at lunch'], ['spam','spam','ham','ham'])
print(m.predict(['free cash','lunch meeting']))
# Explanation: Toy data, for the idea only.

# Expected Output:
# ['spam' 'ham']
