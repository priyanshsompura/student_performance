"""Streamlit interface for product-review sentiment analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import streamlit as st

from text_preprocessing import clean_text


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.pkl"
VECTORIZER_PATH = PROJECT_DIR / "models" / "tfidf_vectorizer.pkl"
METRICS_PATH = PROJECT_DIR / "reports" / "metrics.json"
SAMPLE_REVIEWS = {
    "Excellent product with amazing quality.": "Excellent product with amazing quality.",
    "Very bad product and poor quality.": "Very bad product and poor quality.",
    "I love this product.": "I love this product.",
    "Completely disappointed with this purchase.": (
        "Completely disappointed with this purchase."
    ),
}

st.set_page_config(
    page_title="Product Review Sentiment Analysis",
    page_icon="🛍️",
    layout="wide",
)


@st.cache_resource
def load_artifacts() -> tuple[Any, Any, dict[str, Any]]:
    missing_files = [
        path.name for path in (MODEL_PATH, VECTORIZER_PATH, METRICS_PATH) if not path.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Required model/report files are missing: {', '.join(missing_files)}. "
            "Run `python train_model.py` from the project folder first."
        )
    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not load the saved model files: {error}") from error
    return model, vectorizer, metrics


def set_review_text(review: str) -> None:
    st.session_state.review_input = review


def show_home() -> None:
    st.title("🛍️ Product Review Sentiment Analysis")
    st.subheader("Understand customer feedback with local machine learning")
    st.write(
        "This application uses natural language processing and a trained machine "
        "learning model to classify a product review as positive or negative."
    )
    st.markdown("### Project objective")
    st.write(
        "Clean review text, convert it to TF-IDF features, compare three classifiers, "
        "and predict sentiment for new reviews without sending data to a cloud service."
    )
    st.markdown("### Technologies")
    st.write(
        "Python · Pandas · NumPy · Scikit-learn · TF-IDF · Matplotlib · "
        "Seaborn · Streamlit · Joblib"
    )
    st.info(
        "The included CSV is balanced demonstration data created for this project. "
        "Its metrics are educational and should not be treated as production performance."
    )


def show_prediction(model: Any, vectorizer: Any) -> None:
    st.title("Sentiment prediction")
    st.write("Enter a customer review or choose one of the examples.")
    sample = st.selectbox("Sample reviews", list(SAMPLE_REVIEWS))
    st.button(
        "Use this sample",
        on_click=set_review_text,
        args=(SAMPLE_REVIEWS[sample],),
    )
    review = st.text_area(
        "Product review",
        key="review_input",
        height=160,
        placeholder="For example: The quality is excellent and delivery was quick.",
    )
    if st.button("Predict sentiment", type="primary"):
        if not review.strip():
            st.warning("Please enter a review before requesting a prediction.")
            return
        cleaned_review = clean_text(review)
        if not cleaned_review:
            st.warning("Please enter a review containing readable text.")
            return
        try:
            features = vectorizer.transform([cleaned_review])
            prediction = str(model.predict(features)[0])
        except (ValueError, AttributeError) as error:
            st.error(f"Could not analyze this review: {error}")
            return

        if prediction == "positive":
            st.success("😊 Positive sentiment")
        else:
            st.error("☹️ Negative sentiment")
        st.caption(f"Predicted label: {prediction.title()}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            classes = list(model.classes_)
            confidence = float(probabilities[classes.index(prediction)])
            st.metric("Prediction confidence", f"{confidence:.1%}")
        else:
            st.caption(
                "This model does not provide calibrated probabilities, so no "
                "confidence score is shown."
            )


def show_performance(metrics: dict[str, Any]) -> None:
    st.title("Model performance")
    st.write(f"Selected model: **{metrics['best_model']}**")
    scores = metrics["metrics"]
    columns = st.columns(4)
    for column, label, key in zip(
        columns,
        ("Accuracy", "Precision", "Recall", "F1-score"),
        ("accuracy", "precision", "recall", "f1_score"),
    ):
        column.metric(label, f"{scores[key]:.1%}")

    report_dir = PROJECT_DIR / "reports"
    confusion_path = report_dir / "confusion_matrix.png"
    comparison_path = report_dir / "model_comparison.png"
    for image_path, title in (
        (confusion_path, "Confusion matrix"),
        (comparison_path, "Accuracy and F1-score comparison"),
    ):
        st.markdown(f"### {title}")
        if image_path.is_file():
            st.image(str(image_path), use_container_width=True)
        else:
            st.warning(
                f"{image_path.name} is missing. Run `python train_model.py` to regenerate it."
            )

    with st.expander("Classification report"):
        st.json(metrics["classification_report"])


def main() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ("Home", "Sentiment prediction", "Model performance"))
    try:
        model, vectorizer, metrics = load_artifacts()
    except (FileNotFoundError, RuntimeError) as error:
        st.error(str(error))
        st.stop()

    if page == "Home":
        show_home()
    elif page == "Sentiment prediction":
        show_prediction(model, vectorizer)
    else:
        show_performance(metrics)

    st.sidebar.caption("Runs locally. Review text is not uploaded.")


if __name__ == "__main__":
    main()
