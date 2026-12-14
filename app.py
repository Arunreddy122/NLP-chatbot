import json
import pickle
import random
from pathlib import Path

from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "chatbot_model.pkl"
VECTORIZER_PATH = BASE_DIR / "model" / "vectorizer.pkl"
INTENTS_PATH = BASE_DIR / "dataset" / "intents1.json"

app = Flask(__name__)

with MODEL_PATH.open("rb") as model_file:
    classifier = pickle.load(model_file)

with VECTORIZER_PATH.open("rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

with INTENTS_PATH.open("r", encoding="utf-8") as intents_file:
    intents_data = json.load(intents_file)

RESPONSES_BY_TAG = {
    entry["tag"]: entry["responses"] for entry in intents_data["intents"]
}


def get_chatbot_response(user_message: str) -> str:
    """Predict the intent for a user message and return a matching response."""
    features = vectorizer.transform([user_message])
    predicted_tag = classifier.predict(features)[0]
    candidates = RESPONSES_BY_TAG.get(predicted_tag)
    if not candidates:
        return "I'm sorry, I didn't understand that. Could you rephrase?"
    return random.choice(candidates)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.form["user_input"]
    return get_chatbot_response(user_message)


if __name__ == "__main__":
    app.run(debug=True)
