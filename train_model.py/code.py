
import pandas as pd
import re
import os
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "bnicer_diverse.csv"
MODEL_DIR = BASE_DIR / "models"

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

print("\nORIGINAL DATASET SHAPE:")
print(df.shape)

print("\nCATEGORY DISTRIBUTION:")
print(df["cyberbullying_type"].value_counts())

# Check required columns
required_columns = ["tweet_text", "cyberbullying_type"]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Dataset must contain tweet_text and cyberbullying_type columns.")

# ==========================================
# 2. REMOVE MISSING VALUES AND DUPLICATES
# ==========================================

df = df.dropna(subset=required_columns)
df = df.drop_duplicates(subset=["tweet_text"])

# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


print("\nCleaning text...")

df["clean_text"] = df["tweet_text"].apply(clean_text)

df = df[df["clean_text"].str.len() > 0]

print("Final usable rows:", len(df))

print("\nFINAL CATEGORY DISTRIBUTION:")
print(df["cyberbullying_type"].value_counts())

# ==========================================
# 4. DEFINE INPUT AND OUTPUT
# ==========================================

X = df["clean_text"]
y = df["cyberbullying_type"]

# ==========================================
# 5. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

# ==========================================
# 6. COMBINED WORD + CHARACTER TF-IDF
# ==========================================

print("\nCreating combined TF-IDF features...")

vectorizer = FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=20000,
        min_df=2,
        max_df=0.98,
        sublinear_tf=True
    )),

    ("character", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=15000,
        min_df=2,
        sublinear_tf=True
    ))
])

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF features created successfully!")

# ==========================================
# 7. TRAIN LOGISTIC REGRESSION
# ==========================================

print("\nTraining bNicer model...")

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    C=2.0,
    solver="lbfgs"
)

model.fit(X_train_tfidf, y_train)

print("Training completed!")

# ==========================================
# 8. EVALUATE MODEL
# ==========================================

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")

print("\nMODEL ACCURACY:",
      round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nCONFUSION MATRIX:")

print(confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
))

# ==========================================
# 9. DISPLAY WRONG PREDICTIONS
# ==========================================

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions,
    "Comment": X_test
})

wrong = results[results["Actual"] != results["Predicted"]]

print("\n========== WRONG PREDICTIONS ==========")

print(wrong.head(20).to_string(index=False))

# ==========================================
# 10. SAVE MODEL AND VECTORIZER
# ==========================================

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(
    model,
    MODEL_DIR / "bullying_model.pkl"
)

joblib.dump(
    vectorizer,
    MODEL_DIR / "vectorizer.pkl"
)

print("\nModel and vectorizer saved successfully!")

# ==========================================
# 11. TEST SAMPLE COMMENTS
# ==========================================

test_comments = [
    "You are stupid and nobody likes you.",
    "People from your religion are terrible.",
    "You are too old to understand anything.",
    "Women should not be allowed to work.",
    "Have a nice day, I hope you are doing well."
]

print("\n========== SAMPLE TEST RESULTS ==========")

cleaned_comments = [
    clean_text(comment) for comment in test_comments
]

test_features = vectorizer.transform(cleaned_comments)

test_predictions = model.predict(test_features)
test_probabilities = model.predict_proba(test_features)

for comment, prediction, probability in zip(
    test_comments,
    test_predictions,
    test_probabilities
):
    print("\nComment:", comment)
    print("Predicted category:", prediction)
    print("Confidence:", round(max(probability) * 100, 2), "%")

print("\n========== TRAINING COMPLETED ==========")
