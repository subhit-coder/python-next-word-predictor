import streamlit as st
import numpy as np
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load Model
model = load_model("next_word_model.keras")

# Load Tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Max Length
max_len = 18   # Apna actual max_len daalo

def predict_next_words(seed_text, next_words=5):

    for _ in range(next_words):

        token_list = tokenizer.texts_to_sequences([seed_text])[0]

        token_list = pad_sequences(
            [token_list],
            maxlen=max_len-1,
            padding='pre'
        )

        prediction = model.predict(token_list, verbose=0)

        predicted_index = np.argmax(prediction)

        output_word = ""

        for word, index in tokenizer.word_index.items():
            if index == predicted_index:
                output_word = word
                break

        seed_text += " " + output_word

    return seed_text

st.title("Python Next Word Predictor")

text = st.text_input("Enter Text")

num_words = st.slider(
    "Words to Generate",
    min_value=1,
    max_value=20,
    value=5
)

if st.button("Predict"):

    result = predict_next_words(
        text,
        num_words
    )

    st.success(result)