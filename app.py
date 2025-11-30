from flask import Flask, request, render_template
import joblib
import numpy as np
import re

app = Flask(__name__)

# Load artifacts
model = joblib.load("fake_job_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
scaler = joblib.load("numeric_scaler.pkl")
feat_cols = joblib.load("feature_columns.pkl")

# small helper functions (should match train_model.py)
def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^A-Za-z0-9 @\.\-\n]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

def contains_url(text):
    return int(bool(re.search(r"(https?://|www\.)", text, re.IGNORECASE)))

def contains_phone(text):
    return int(bool(re.search(r"\b\d{6,15}\b", text)))

def contains_email(text):
    # simple but effective email regex
    return int(bool(re.search(r"\b[\w\.-]+@[\w\.-]+\.\w{2,}\b", text)))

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

def suspicious_domain_present(text):
    return int(bool(re.search(r"\.(cc|xyz|ru|top|info|biz|online)\b", text)))

def all_caps_ratio(text):
    words = re.findall(r"\b[A-Za-z]{2,}\b", text)
    if not words:
        return 0.0
    caps = sum(1 for w in words if w.isupper())
    return caps / len(words)

# Rule-based override: if any of these are true, label FAKE immediately
def rule_based_check(text):
    t = text.lower()
    # obvious payment + id requests + whatsapp/telegram + suspicious domain or phone + "no experience required" + extremely high salaries
    if ("registration fee" in t) or ("paytm" in t) or ("google pay" in t) or ("upi" in t):
        return True
    if "send your aadhaar" in t or "send your aadhar" in t or "send your pan" in t or "copy of your aadhaar" in t:
        return True
    if "send your bank" in t or "bank details" in t or "account number" in t:
        return True
    if "whatsapp" in t or "telegram" in t or re.search(r"\b\d{6,15}\b", t):
        # phone numbers + whatsapp often scammy when combined with payment requests
        if "apply" in t or "start immediately" in t or "limited seats" in t:
            return True
    if suspicious_domain_present(t):
        return True
    # extreme salary signals (you can tune thresholds)
    if re.search(r"\b\d{4,}(?:\s*per|\s*weekly|\s*monthly|\s*week)\b", t):
        return True
    return False

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    user_text = request.form["jobtext"] or ""
    # quick rule check
    if rule_based_check(user_text):
        debug_info = {
            "input_text": user_text,
            "predicted_label": 1,
            "result_text": "🔴 FAKE JOB (Rule override)",
            "confidence": 1.0,
            "raw_probabilities": [0.0, 1.0]
        }
        return render_template("index.html", prediction=debug_info["result_text"], text=user_text, debug=debug_info)

    # build features same way as training
    text_clean = clean_text(user_text)
    X_text = vectorizer.transform([text_clean])

    nums = [
        contains_url(user_text),
        contains_phone(user_text),
        contains_email(user_text),
        contains_payment_terms(user_text),
        contains_id_request(user_text),
        contains_whatsapp_telegram(user_text),
        suspicious_domain_present(user_text),
        all_caps_ratio(user_text),
        len(text_clean.split())
    ]
    nums_arr = np.array(nums, dtype=float).reshape(1, -1)
    nums_scaled = scaler.transform(nums_arr)

    from scipy.sparse import hstack
    X_full = hstack([X_text, nums_scaled])

    # model predict
    proba = model.predict_proba(X_full)[0]
    label = int(model.predict(X_full)[0])
    confidence = float(np.max(proba))
    result = "🔴 FAKE JOB" if label == 1 else "🟢 REAL JOB"

    debug_info = {
        "input_text": user_text,
        "predicted_label": label,
        "result_text": result,
        "confidence": confidence,
        "raw_probabilities": proba.tolist()
    }
    return render_template("index.html", prediction=result, text=user_text, debug=debug_info)

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=10000)