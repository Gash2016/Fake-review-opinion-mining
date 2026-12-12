import os
import joblib
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

app = Flask(__name__)
MODEL_PATH = os.path.join("models", "best_opinion_model.joblib")


def load_or_init_model():
    if os.path.exists(MODEL_PATH):
        bundle = joblib.load(MODEL_PATH)
        return bundle["pipeline"], bundle.get("model_name", "Trained Classifier")

    # Fallback demo pipeline when no pre-trained artifact is present yet
    sample_texts = [
        "Best product ever buy now amazing quality five stars guaranteed!",
        "Buy this immediately super awesome item everyone should purchase today!",
        "The battery lasts about six hours under light web browsing, though the charger is short.",
        "Build quality feels solid for the price, but setup took twenty minutes.",
    ]
    sample_labels = [1, 1, 0, 0]  # 1 = Deceptive/Fake, 0 = Genuine

    demo_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", LogisticRegression()),
    ])
    demo_pipe.fit(sample_texts, sample_labels)
    return demo_pipe, "Fallback Demo (Logistic Regression)"


model_pipeline, active_model_name = load_or_init_model()


@app.route("/", methods=["GET", "POST"])
def index():
    review_text = ""
    prediction_label = None
    action_status = None

    if request.method == "POST":
        review_text = request.form.get("review_text", "").strip()
        if review_text:
            pred = model_pipeline.predict([review_text])[0]
            if int(pred) == 1:
                prediction_label = "Deceptive / Likely Fake Review"
                action_status = "Flagged for Removal"
            else:
                prediction_label = "Genuine Review"
                action_status = "Retained for Display"

    return render_template(
        "index.html",
        model_name=active_model_name,
        review_text=review_text,
        prediction_label=prediction_label,
        action_status=action_status,
    )


if __name__ == "__main__":
    app.run(debug=True)
