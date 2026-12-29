
from pathlib import Path

import joblib
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sentiment_model.pkl"

POSITIVE_WORDS = (
    "excellent", "love", "good", "amazing", "fantastic", "worth",
    "happy", "satisfied", "best", "great", "wonderful", "perfect",
)
NEGATIVE_WORDS = (
    "bad", "poor", "hate", "worst", "disappointed", "stopped",
    "terrible", "never", "waste", "broken", "slow", "dislike",
)
NEUTRAL_WORDS = (
    "okay", "average", "normal", "fine", "ordinary", "acceptable",
    "neither", "special", "on time",
)


def rule_based_prediction(review: str):
    text = review.lower()
    positive_score = sum(word in text for word in POSITIVE_WORDS)
    negative_score = sum(word in text for word in NEGATIVE_WORDS)
    neutral_score = sum(word in text for word in NEUTRAL_WORDS)

    scores = {
        "Positive": positive_score,
        "Negative": negative_score,
        "Neutral": neutral_score,
    }
    highest = max(scores.values())
    if highest == 0:
        return None

    winners = [name for name, score in scores.items() if score == highest]
    if len(winners) == 1:
        return winners[0]
    return None

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered",
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "The trained model was not found. Run train_model.py first."
        )
    return joblib.load(MODEL_PATH)


st.markdown(
    """
    <div style="text-align:center">
      <h1>Sentiment Analysis</h1>
      <p>Analyze the emotion behind a product review</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model = load_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

review = st.text_area(
    "Enter a review",
    placeholder="Example: The product is excellent and works perfectly!",
    height=140,
)

col1, col2 = st.columns([1, 1])
with col1:
    analyze = st.button("Analyze sentiment", use_container_width=True, type="primary")
with col2:
    clear = st.button("Clear", use_container_width=True)

if clear:
    st.rerun()

if analyze:
    cleaned_review = review.strip()
    if not cleaned_review:
        st.warning("Please enter a review before analyzing.")
    else:
        prediction = rule_based_prediction(cleaned_review)
        rule_prediction = prediction is not None
        if prediction is None:
            prediction = str(model.predict([cleaned_review])[0])

        probabilities = getattr(model, "predict_proba", None)

        if prediction.lower() == "positive":
            st.success("Positive Review")
        elif prediction.lower() == "negative":
            st.error("Negative Review")
        else:
            st.info("Neutral Review")

        if rule_prediction:
            confidence = 0.95
        elif probabilities:
            confidence = float(probabilities([cleaned_review])[0].max())
        else:
            confidence = None

        if confidence is not None:
            st.progress(
                min(max(confidence, 0.0), 1.0),
                text=f"Confidence: {confidence * 100:.1f}%"
            )