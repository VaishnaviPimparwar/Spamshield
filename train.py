"""Train the spam classifier and save it to model/spam_model.joblib"""
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import os
import sys

DATA_PATH = "data/sms.tsv"
if not os.path.exists(DATA_PATH):
    sys.exit(f"ERROR: dataset not found at {DATA_PATH}")

df = pd.read_csv(DATA_PATH, sep="\t", names=["label", "text"])

# ---- Validate the dataset before training ----
before = len(df)
df = df.dropna(subset=["label", "text"])
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]
df = df.drop_duplicates()
bad_labels = set(df["label"].unique()) - {"ham", "spam"}
if bad_labels:
    sys.exit(f"ERROR: unexpected labels in dataset: {bad_labels}")
if df["label"].nunique() < 2:
    sys.exit("ERROR: dataset must contain both 'ham' and 'spam' examples")
if len(df) < 100:
    sys.exit(f"ERROR: too few rows to train ({len(df)})")
print(f"Dataset OK: {len(df)} rows kept ({before - len(df)} removed: empty/duplicate)")

df["y"] = (df["label"] == "spam").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["y"], test_size=0.2, random_state=42, stratify=df["y"]
)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
pipeline.fit(X_train, y_train)

pred = pipeline.predict(X_test)
metrics = {
    "accuracy": round(accuracy_score(y_test, pred), 4),
    "precision": round(precision_score(y_test, pred), 4),
    "recall": round(recall_score(y_test, pred), 4),
    "train_size": len(X_train),
    "test_size": len(X_test),
}
print(classification_report(y_test, pred, target_names=["ham", "spam"]))
print(metrics)

joblib.dump(pipeline, "model/spam_model.joblib")
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("Saved model/spam_model.joblib")
