from pathlib import Path

import joblib


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_classifier_model.pkl"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run `python train_model.py` first."
        )
    return joblib.load(MODEL_PATH)


def predict_email(email_text: str) -> tuple[str, float]:
    model = load_model()
    prediction = model.predict([email_text])[0]
    probabilities = model.predict_proba([email_text])[0]
    class_index = list(model.classes_).index(prediction)
    probability = probabilities[class_index]
    label = "spam" if prediction == 1 else "not spam"
    return label, probability


def main() -> None:
    print("Spam Mail Classifier")
    print("Type an email message and press Enter.")
    email_text = input("Email: ").strip()

    if not email_text:
        print("Please enter some email text.")
        return

    label, probability = predict_email(email_text)
    print(f"Prediction: {label}")
    print(f"Confidence: {probability:.2%}")


if __name__ == "__main__":
    main()
