# train_model.py
import re
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils import resample
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

# -----------------------
# Text cleaning & helpers
# -----------------------
def clean_text(text):
    text = str(text)
    # remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # keep common punctuation minimal; remove everything else
    text = re.sub(r"[^A-Za-z0-9 @\.\-\n]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

def contains_url(text):
    return int(bool(re.search(r"(https?://|www\.)", text, re.IGNORECASE)))

def contains_phone(text):
    # looks for sequences of digits of length 6-15 (phone numbers)
    return int(bool(re.search(r"\b\d{6,15}\b", text)))

def contains_payment_terms(text):
    terms = ["registration fee", "pay", "payment", "deposit", "refundable", "transfer", "gpay", "google pay", "upi", "paytm"]
    t = text.lower()
    return int(any(term in t for term in terms))

def contains_id_request(text):
    terms = ["aadhaar", "pan card", "passport", "id card", "id proof"]
    t = text.lower()
    return int(any(term in t for term in terms))

def contains_whatsapp_telegram(text):
    terms = ["whatsapp", "telegram", "wa.me", "telegram.me"]
    t = text.lower()
    return int(any(term in t for term in terms))

def contains_email(text):
    return int(bool(re.search(r"\b[\w\.-]+@[\w\.-]+\.\w{2,}\b", text)))

def all_caps_ratio(text):
    # ratio of words in full caps (useful signal for URGENT/CONGRATS)
    words = re.findall(r"\b[A-Za-z]{2,}\b", text)
    if not words:
        return 0.0
    caps = sum(1 for w in words if w.isupper())
    return caps / len(words)

# A small list of phishing-ish domains/strange TLDs
def suspicious_domain_present(text):
    # look for .cc .xyz .ru etc
    return int(bool(re.search(r"\.(cc|xyz|ru|top|info|biz|online)\b", text))) 

# -----------------------
# Load and prepare dataset
# -----------------------
print("Loading dataset...")
df = pd.read_csv("fake_job_postings.csv")

# Choose useful text columns (use a combination similar to what you used earlier)
text_cols = []
for c in ["title","company_profile","description","requirements","benefits","location"]:
    if c in df.columns:
        text_cols.append(c)

if not text_cols:
    # fallback to whole row combined
    df["text_combined"] = df.astype(str).agg(" ".join, axis=1)
    text_cols = ["text_combined"]

df["text_raw"] = df[text_cols].fillna("").agg(" ".join, axis=1)
df["text_clean"] = df["text_raw"].apply(clean_text)

# Create engineered features
print("Creating engineered features...")
df["has_url"] = df["text_raw"].apply(contains_url)
df["has_phone"] = df["text_raw"].apply(contains_phone)
df["has_email"] = df["text_raw"].apply(contains_email)
df["has_payment"] = df["text_raw"].apply(contains_payment_terms)
df["has_id_request"] = df["text_raw"].apply(contains_id_request)
df["has_whatsapp_telegram"] = df["text_raw"].apply(contains_whatsapp_telegram)
df["suspicious_domain"] = df["text_raw"].apply(suspicious_domain_present)
df["all_caps_ratio"] = df["text_raw"].apply(all_caps_ratio)
df["word_count"] = df["text_clean"].apply(lambda t: len(t.split()))

# label
y = df["fraudulent"]

# Remove empty text rows (if any)
mask_nonempty = df["text_clean"].str.strip() != ""
df = df[mask_nonempty].copy()

# -----------------------
# Balance classes by upsampling minority (fake)
# -----------------------
print("Balancing classes by upsampling minority class...")
df_major = df[df.fraudulent == 0]
df_minor = df[df.fraudulent == 1]

if len(df_minor) == 0:
    raise SystemExit("No fake examples found in dataset!")

df_minor_up = resample(df_minor, replace=True, n_samples=len(df_major), random_state=42)
df_balanced = pd.concat([df_major, df_minor_up]).sample(frac=1, random_state=42).reset_index(drop=True)

# -----------------------
# Feature matrices
# -----------------------
print("Vectorizing text (TF-IDF)...")
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=50000)
X_text = vectorizer.fit_transform(df_balanced["text_clean"])

# numeric features to append
feat_cols = ["has_url","has_phone","has_email","has_payment","has_id_request",
             "has_whatsapp_telegram","suspicious_domain","all_caps_ratio","word_count"]
X_nums = df_balanced[feat_cols].fillna(0).astype(float).values

# scale numeric features
scaler = StandardScaler()
X_nums_scaled = scaler.fit_transform(X_nums)

# combine sparse TF-IDF with dense numeric features
from scipy.sparse import hstack
X = hstack([X_text, X_nums_scaled])

y = df_balanced["fraudulent"].values

# -----------------------
# Train/test split
# -----------------------
print("Train/test split...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# -----------------------
# Train model: LinearSVC + CalibratedClassifierCV (probabilities)
# -----------------------
print("Training LinearSVC + calibrator...")
base_clf = LinearSVC(max_iter=5000, class_weight="balanced")
clf = CalibratedClassifierCV(base_clf, cv=3)   # gives predict_proba

clf.fit(X_train, y_train)

# -----------------------
# Evaluate
# -----------------------
print("Evaluating...")
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:,1]

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------
# Save artifacts
# -----------------------
print("Saving model and vectorizer...")
joblib.dump(clf, "fake_job_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
joblib.dump(scaler, "numeric_scaler.pkl")

# Save feature order so the app can recreate numeric features easily
joblib.dump(feat_cols, "feature_columns.pkl")

print("Model saved successfully!")
