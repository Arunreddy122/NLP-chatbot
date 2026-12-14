# College Chatbot Using ML and NLP

A Python-based college inquiry chatbot built with Natural Language Processing (NLP) and Machine Learning. It classifies user queries into predefined intents from a college FAQ dataset and returns relevant responses via a Flask web backend and a Jupyter Notebook training pipeline.

## Overview

- **Intent Dataset (`dataset/intents1.json`):** Contains tagged college-related intents (greetings, courses, admissions, fees, hostel, library, placements, campus facilities, etc.) with sample patterns and responses.
- **Notebook Pipeline (`Chatbot.ipynb`):** Preprocesses text with NLTK (`WordNetLemmatizer` and WordNet synonym augmentation), builds a bag-of-words representation, and trains a PyTorch neural network classifier (`model.pth`) for intent prediction.
- **Flask Application (`app.py`):** Loads the serialized classifier (`model/chatbot_model.pkl`), vectorizer (`model/vectorizer.pkl`), and `dataset/intents1.json` to serve responses through a `/chat` `POST` endpoint.

## Project Structure

```text
NLP-chatbot/
├── app.py                  # Flask web server and /chat inference endpoint
├── Chatbot.ipynb           # Data preprocessing, training, and evaluation notebook
├── model.pth               # Saved PyTorch model weights from Chatbot.ipynb
├── dataset/
│   └── intents1.json       # Intent tags, patterns, and responses
├── model/
│   ├── chatbot_model.pkl   # Trained serialized classifier used by app.py
│   └── vectorizer.pkl      # Text vectorizer used by app.py
├── static/
│   └── styles.css          # Stylesheet for the web interface
└── templates/              # HTML templates (expects index.html for the / route)
```

## Tech Stack

- **Language:** Python
- **Web Framework:** Flask
- **NLP & ML:** NLTK, NumPy, scikit-learn, PyTorch

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Arunreddy122/NLP-chatbot.git
   cd NLP-chatbot
   ```

2. **Install dependencies:**
   ```bash
   pip install flask scikit-learn nltk numpy torch
   ```

3. **Run the Flask app:**
   Ensure `templates/index.html` is present for the `/` route, then start the server:
   ```bash
   python app.py
   ```

4. **Explore or retrain the model:**
   Open `Chatbot.ipynb` in Jupyter Notebook or JupyterLab to inspect preprocessing, synonym augmentation, and PyTorch model training.
