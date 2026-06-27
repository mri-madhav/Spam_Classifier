from pathlib import Path
import re

import joblib
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_classifier_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.txt"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run `python train_model.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def predict_email(model, email_text: str) -> tuple[str, float]:
    prediction = model.predict([email_text])[0]
    probabilities = model.predict_proba([email_text])[0]
    class_index = list(model.classes_).index(prediction)
    confidence = probabilities[class_index]
    label = "Spam" if prediction == 1 else "Not Spam"
    return label, confidence


def find_risk_signals(email_text: str) -> list[str]:
    text = email_text.lower()
    signals = []

    if re.search(r"\b(overdue|urgent|immediate|final notice|past due)\b", text):
        signals.append("urgent language")
    if re.search(r"\b(invoice|payment|pay|billing|account)\b", text):
        signals.append("payment-related wording")
    if re.search(r"\b(required|verify|confirm|click|update|login)\b", text):
        signals.append("action request")
    if re.search(r"https?://|www\.", text):
        signals.append("link included")
    if sum(1 for char in email_text if char.isupper()) >= 10:
        signals.append("high uppercase usage")
    if email_text.count("!") >= 2:
        signals.append("multiple exclamation marks")

    return signals


def final_prediction(model, email_text: str) -> tuple[str, float, list[str], bool]:
    label, confidence = predict_email(model, email_text)
    risk_signals = find_risk_signals(email_text)
    rule_assisted = False

    if label == "Not Spam" and len(risk_signals) >= 3:
        label = "Spam"
        confidence = max(confidence, 0.85)
        rule_assisted = True

    return label, confidence, risk_signals, rule_assisted


def main() -> None:
    st.set_page_config(
        page_title="Spam Mail Classifier",
        page_icon="📧",
        layout="centered",
    )

    st.title("Spam Mail Classifier")
    st.write("Enter an email message to check whether it is spam or not spam.")

    model = load_model()
    email_text = st.text_area(
        "Email message",
        height=220,
        placeholder="Paste or type an email message here...",
    )

    if st.button("Predict", type="primary"):
        if not email_text.strip():
            st.warning("Please enter an email message.")
            return

        label, confidence, risk_signals, rule_assisted = final_prediction(model, email_text)
        if label == "Spam":
            st.error(f"Prediction: {label}")
        else:
            st.success(f"Prediction: {label}")

        st.metric("Confidence", f"{confidence:.2%}")
        if rule_assisted:
            st.info("Flagged using additional phishing-risk checks.")
        if risk_signals:
            st.write("Risk signals:", ", ".join(risk_signals))

    with st.expander("Model details"):
        st.write("Algorithm: Multinomial Naive Bayes")
        st.write("Feature extraction: CountVectorizer")
        if METRICS_PATH.exists():
            st.text(METRICS_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
