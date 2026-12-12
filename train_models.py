import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = os.environ.get("REVIEW_DATA_PATH", "data/reviews.csv")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def get_classifiers():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Support Vector Machine": LinearSVC(random_state=42),
    }


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}'. Place your CSV with 'text' and 'label' columns there."
        )

    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"])
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"].astype(str),
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    best_score = -1.0
    best_name = None
    best_pipeline = None

    for name, clf in get_classifiers().items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")),
            ("clf", clf),
        ])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="weighted")
        print(f"=== {name} ===")
        print(f"Accuracy: {acc:.4f} | Weighted F1: {f1:.4f}")
        print(classification_report(y_test, preds))

        if f1 > best_score:
            best_score = f1
            best_name = name
            best_pipeline = pipeline

    artifact_path = os.path.join(MODEL_DIR, "best_opinion_model.joblib")
    joblib.dump({"model_name": best_name, "pipeline": best_pipeline}, artifact_path)
    print(f"Saved best model ({best_name}, F1={best_score:.4f}) to {artifact_path}")


if __name__ == "__main__":
    main()
