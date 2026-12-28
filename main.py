import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Streamlit page configuration
st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="centered"
)

st.title("🐦 Twitter Tweets Sentiment Analysis")
st.write("Enter a tweet to predict its sentiment: Negative, Neutral, or Positive.")


# Load the trained model and tokenizer
@st.cache_resource
def load_resources():
    model = load_model("model.h5")

    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    return model, tokenizer


try:
    model, tokenizer = load_resources()

except Exception as e:
    st.error(f"Error loading model or tokenizer: {e}")
    st.stop()


# Tweet input
tweet = st.text_area(
    "Enter the Tweet:",
    placeholder="Type your tweet here...",
    height=120
)


# Predict sentiment
if st.button("Predict Sentiment", type="primary"):

    if not tweet.strip():
        st.warning("Please enter a tweet before predicting.")

    else:
        try:
            # Convert tweet into a sequence of tokens
            sequences = tokenizer.texts_to_sequences([tweet])

            # Pad sequence to match the model's expected input length
            sequences = pad_sequences(
                sequences,
                maxlen=99,
                padding="post"
            )

            # Model prediction
            prediction = model.predict(sequences, verbose=0)

            # Get predicted class
            prediction_class = int(np.argmax(prediction, axis=1)[0])

            # Map class indices to sentiments
            sentiment_map = {
                0: "Negative",
                1: "Neutral",
                2: "Positive"
            }

            if prediction_class in sentiment_map:
                sentiment = sentiment_map[prediction_class]

                st.subheader("Prediction Result")

                if sentiment == "Positive":
                    st.success(f"😊 Sentiment: {sentiment}")
                elif sentiment == "Negative":
                    st.error(f"😞 Sentiment: {sentiment}")
                else:
                    st.info(f"😐 Sentiment: {sentiment}")

            else:
                st.error(
                    f"Unexpected prediction class: {prediction_class}"
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")
