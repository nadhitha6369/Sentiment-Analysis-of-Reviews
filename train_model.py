
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sentiment_model.pkl"


def find_dataset() -> Path:
    candidates = [
        BASE_DIR / "reviews.csv",
        BASE_DIR / "Dataset – reviews.csv",
        BASE_DIR / "Dataset - reviews.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Dataset not found. Place it beside train_model.py as "
        "'reviews.csv' or 'Dataset – reviews.csv'."
    )


def validate_dataset(data: pd.DataFrame) -> None:
    if not {"review", "sentiment"}.issubset(data.columns):
        raise ValueError("Dataset must contain 'review' and 'sentiment' columns.")
    if data[["review", "sentiment"]].isna().any().any():
        raise ValueError("Dataset contains missing review or sentiment values.")
    if data["sentiment"].nunique() < 2:
        raise ValueError("Dataset must contain at least two sentiment classes.")


dataset_path = find_dataset()
data = pd.read_csv(dataset_path)
validate_dataset(data)

X = data["review"].astype(str).str.strip()
y = data["sentiment"].astype(str).str.strip()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

model = Pipeline(
    [
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                sublinear_tf=True,
            ),
        ),
        ("classifier", ComplementNB(alpha=0.5)),
    ]
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Dataset: {dataset_path.name}")
print(f"Model training completed!")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

joblib.dump(model, MODEL_PATH)
print(f"\nModel saved to: {MODEL_PATH}")