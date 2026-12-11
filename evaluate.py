
import pandas as pd
import joblib
import re

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. FILE PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR / "dataset" / "bnicer_train.csv"
)

MODEL_PATH = BASE_DIR / "models" / "bullying_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizer.pkl"

OUTPUT_PATH = BASE_DIR / "independent_test_predictions.csv"


# =====================================
# 2. LOAD DATASET
# =====================================

print("\n========== BNICER INDEPENDENT EVALUATION ==========\n")

df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")

required_columns = ["tweet_text", "cyberbullying_type"]

if not all(column in df.columns for column in required_columns):
    raise ValueError("CSV must contain tweet_text and cyberbullying_type columns.")

df = df.dropna(subset=required_columns).copy()

df["tweet_text"] = df["tweet_text"].astype(str)
df["cyberbullying_type"] = (
    df["cyberbullying_type"].astype(str).str.strip()
)

print("Total testing comments:", len(df))


# =====================================
# 3. LOAD TRAINED MODEL
# =====================================

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

print("Model loaded successfully.")


# =====================================
# 4. CLEAN TEXT
# =====================================

def clean_text(text):

    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# =====================================
# 5. PREDICT COMMENTS
# =====================================

cleaned_texts = df["tweet_text"].apply(clean_text)

features = vectorizer.transform(cleaned_texts)

predictions = model.predict(features)

df["Predicted Category"] = predictions

df["Correct Prediction"] = (
    df["cyberbullying_type"] == df["Predicted Category"]
)

if hasattr(model, "predict_proba"):

    probabilities = model.predict_proba(features)

    df["Confidence (%)"] = (
        probabilities.max(axis=1) * 100
    ).round(2)


# =====================================
# 6. MODEL EVALUATION
# =====================================

y_true = df["cyberbullying_type"]
y_pred = df["Predicted Category"]

accuracy = accuracy_score(y_true, y_pred)

print("\n========== MODEL ACCURACY ==========")
print(f"Independent Test Accuracy: {accuracy * 100:.2f}%")

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_true,
    y_pred,
    labels=model.classes_,
    zero_division=0
)

print(report)


# =====================================
# 7. CONFUSION MATRIX
# =====================================

print("\n========== CONFUSION MATRIX ==========")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=model.classes_
)

print("Category order:")
print(list(model.classes_))

print(cm)


# =====================================
# 8. CATEGORY-WISE RESULTS
# =====================================

print("\n========== CATEGORY-WISE ACCURACY ==========")

category_results = (
    df.groupby("cyberbullying_type")["Correct Prediction"]
    .agg(["sum", "count", "mean"])
)

category_results["Accuracy (%)"] = (
    category_results["mean"] * 100
).round(2)

print(category_results[["sum", "count", "Accuracy (%)"]])


# =====================================
# 9. SAVE PREDICTIONS
# =====================================

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\nResults saved successfully!")
print("File:", OUTPUT_PATH)

print("\n========== EVALUATION COMPLETED ==========")
