# Product Review Sentiment Analysis

A local machine-learning project that classifies product reviews as **positive** or **negative**. It cleans text, extracts TF-IDF features, compares three scikit-learn classifiers, saves the best model, and provides a Streamlit interface for predictions.

## Dataset

`dataset/product_reviews.csv` contains 200 balanced, hand-written demonstration reviews about common consumer products. It was created for this project and is **not** a downloaded or independently validated public dataset. The examples are useful for demonstrating the workflow, but metrics from this small sample are not representative of real-world customer feedback.

Required CSV columns: `review_id`, `product_name`, `review_text`, and `sentiment` (`positive` or `negative`).

## Features

- Cleans HTML, punctuation, casing, and excess whitespace; removes empty and duplicate reviews.
- Uses a stratified 80/20 train/test split with `random_state=42`.
- Fits TF-IDF on training reviews only, then transforms test and user-entered reviews with that fitted vectorizer.
- Compares Logistic Regression, Multinomial Naive Bayes, and LinearSVC; selects the highest positive-class F1-score.
- Saves the fitted model and vectorizer with Joblib.
- Generates a confusion matrix, a model accuracy/F1 comparison chart, and machine-readable evaluation metrics.
- Includes a local Streamlit UI for predictions, example reviews, and performance results.

## Technologies

Python, Pandas, NumPy, Scikit-learn, TF-IDF, Matplotlib, Seaborn, Streamlit, and Joblib.

## Folder structure

```text
product-review-sentiment-analysis/
├── dataset/
│   └── product_reviews.csv
├── models/                         # Created by training (ignored by Git)
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
├── reports/                        # Created by training
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   └── metrics.json
├── train_model.py
├── app.py
├── text_preprocessing.py
├── requirements.txt
├── README.md
└── .gitignore
```

## What each file does

- `dataset/product_reviews.csv`: labeled demonstration review data.
- `train_model.py`: validates and cleans the dataset, trains and evaluates the three models, then saves the best model, vectorizer, and reports.
- `text_preprocessing.py`: shared text cleaning used during both training and prediction.
- `app.py`: Streamlit pages for the project introduction, review prediction, and model performance.
- `requirements.txt`: Python libraries needed to run the project.
- `.gitignore`: excludes virtual environments, Python cache files, and generated model/report files from Git.
- `models/`: generated trained model and fitted TF-IDF vectorizer.
- `reports/`: generated plots and JSON evaluation metrics.

## Run in VS Code on Windows

Open this project folder in VS Code. In the integrated **PowerShell** terminal, run:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

If PowerShell blocks virtual-environment activation, allow it for the current terminal session and activate again:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\venv\Scripts\Activate.ps1
```

Open [http://localhost:8501](http://localhost:8501) in your browser. Training must finish successfully once before starting the app. The app loads the saved files; it does not retrain on startup.

## Training and evaluation

Run `python train_model.py` from this folder. The script prints dataset details, missing-value counts, per-model classification reports, and the selected model. It creates:

- `models/sentiment_model.pkl`: best trained classifier.
- `models/tfidf_vectorizer.pkl`: fitted TF-IDF transformer.
- `reports/confusion_matrix.png`: test-set confusion matrix for the selected model.
- `reports/model_comparison.png`: accuracy and F1-score chart for all three models.
- `reports/metrics.json`: accuracy, precision, recall, F1-score, comparison data, test split report, and confusion matrix.

Precision, recall, and F1-score use `positive` as the positive class. Model selection is based on that class's F1-score. A LinearSVC does not provide calibrated probabilities; the app only shows a confidence score when the selected estimator supports `predict_proba`.

## Example predictions

- `Excellent product with amazing quality.` → typically positive.
- `Very bad product and poor quality.` → typically negative.
- `I love this product.` → typically positive.
- `Completely disappointed with this purchase.` → typically negative.

Actual output depends on the training split and model scores. The sample corpus is small, so test and unseen-review results may vary.

## Troubleshooting

- **Dataset not found / invalid CSV:** ensure the required file and columns are present under `dataset/`.
- **Missing model files:** run `python train_model.py` before starting Streamlit.
- **Dependency installation fails:** use a supported local Python installation (3.10 or newer) and install with `python -m pip install -r requirements.txt`.
- **PowerShell activation is blocked:** use the process-scoped execution policy command above.

## Future improvements

- Train and validate against a larger, representative public product-review dataset.
- Add cross-validation, class-imbalance analysis, and model/pipeline versioning.
- Expand preprocessing and evaluate domain-specific features.
- Add multilingual sentiment support and user feedback for ongoing evaluation.
