"""
Streamlit prediction app

Definition:
A small web form.

Purpose:
Predict iris species.
"""
import streamlit as st
from predictor import predict

st.title("Iris species predictor")
values = [st.number_input(n, min_value=0.1, value=v) for n, v in
          [("Sepal length", 5.1), ("Sepal width", 3.5), ("Petal length", 1.4), ("Petal width", 0.2)]]
if st.button("Predict"):
    st.success(predict(values))
