from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "emails.csv"
MODEL_PATH = BASE_DIR / "spam_classifier_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.txt"


def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    data = pd.read_csv(DATASET_PATH)
    required_columns = {"text", "spam"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")

    data = data.dropna(subset=["text", "spam"]).copy()
    data["text"] = data["text"].astype(str)
    data["spam"] = data["spam"].astype(int)
    return data


def build_model() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "vectorizer",
                CountVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                ),
            ),
            ("classifier", MultinomialNB()),
        ]
    )


def main() -> None:
    data = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"],
        data["spam"],
        test_size=0.2,
        random_state=42,
        stratify=data["spam"],
    )

    model = build_model()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        target_names=["not spam", "spam"],
    )
    matrix = confusion_matrix(y_test, predictions)

    metrics = (
        "Spam Mail Classifier - Naive Bayes\n"
        "==================================\n\n"
        f"Dataset rows: {len(data)}\n"
        f"Training rows: {len(x_train)}\n"
        f"Testing rows: {len(x_test)}\n"
        f"Accuracy: {accuracy:.4f}\n\n"
        "Classification Report:\n"
        f"{report}\n"
        "Confusion Matrix:\n"
        "[[true_not_spam false_spam]\n"
        " [false_not_spam true_spam]]\n"
        f"{matrix}\n"
    )

    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(metrics, encoding="utf-8")

    print(metrics)
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
