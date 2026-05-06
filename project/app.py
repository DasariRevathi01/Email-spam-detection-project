import os
import pickle
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from model import predict, MODEL_PATH, TOKENIZER_PATH

app = Flask(__name__)

_model = None
_tokenizer = None


def get_model():
    global _model, _tokenizer
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at '{MODEL_PATH}'. Run: python model.py"
            )
        if not os.path.exists(TOKENIZER_PATH):
            raise FileNotFoundError(
                f"Tokenizer not found at '{TOKENIZER_PATH}'. Run: python model.py"
            )
        print("Loading model and tokenizer...")
        _model = load_model(MODEL_PATH)
        with open(TOKENIZER_PATH, "rb") as f:
            _tokenizer = pickle.load(f)
        print("Model loaded successfully.")
    return _model, _tokenizer


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        data = request.get_json()
        if not data or "text" not in data:
            return jsonify({"error": "Missing 'text' field in request body."}), 400

        text = data["text"].strip()
        if not text:
            return jsonify({"error": "Text cannot be empty."}), 400

        if len(text) > 5000:
            return jsonify({"error": "Text too long. Max 5000 characters."}), 400

        model, tokenizer = get_model()
        result = predict(text, model=model, tokenizer=tokenizer)
        return jsonify(result)

    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/health", methods=["GET"])
def health():
    model_ready = os.path.exists(MODEL_PATH) and os.path.exists(TOKENIZER_PATH)
    return jsonify(
        {
            "status": "ok",
            "model_ready": model_ready,
        }
    )


if __name__ == "__main__":
    print("Starting Email Spam Detector API...")
    print("Visit http://127.0.0.1:5000 in your browser")
    app.run(debug=True, host="0.0.0.0", port=5000)
