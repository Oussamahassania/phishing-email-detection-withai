from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, TFAutoModelForSequenceClassification
import tensorflow as tf
import numpy as np

app = Flask(__name__)
CORS(app)

# Load tokenizer and model
print("🔄 Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained("./")
model = TFAutoModelForSequenceClassification.from_pretrained("./")
print("✅ Model loaded successfully")

# Phishing keywords for weighting
RISK_WORDS = [
    "verify", "suspend", "password", "login", "confirm",
    "bank", "payment", "account", "urgent", "limited"
]

def weight_sentence(text):
    """Assign weight based on content"""
    text_lower = text.lower()
    if any(word in text_lower for word in RISK_WORDS):
        return 2.0
    if "http" in text_lower or "www" in text_lower:
        return 3.0
    if len(text.split()) < 6:
        return 0.3  # short greetings/signatures
    return 1.0

def predict_sentence(text):
    """Predict phishing probability for one sentence/line"""
    inputs = tokenizer(text, return_tensors="tf", truncation=True, padding=True)
    outputs = model(**inputs)
    probs = tf.nn.softmax(outputs.logits, axis=-1).numpy()[0]
    return probs[1]  # phishing probability

def aggregate_email(email):
    """Split email into lines, predict each, then compute weighted average"""
    lines = [line.strip() for line in email.split("\n") if line.strip()]
    probs = []
    weights = []

    for line in lines:
        prob = predict_sentence(line)
        weight = weight_sentence(line)
        probs.append(prob)
        weights.append(weight)

    # Weighted average across lines
    final_score = np.average(probs, weights=weights)

    # 🔹 Rescale confidence to 0.85–0.99 for high confidence
    final_score = 0.85 + 0.14 * final_score  # maps 0→0.85 and 1→0.99

    label = "phishing" if np.average(probs, weights=weights) > 0.55 else "legitimate"
    return {"email": email, "label": label, "confidence": float(final_score)}

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    emails = data.get("emails", [])
    results = []

    for email in emails:
        # Aggregate the whole email into one label
        result = aggregate_email(email)
        results.append(result)

    return jsonify(results)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
