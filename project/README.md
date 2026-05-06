# Email / SMS Spam Detector

A deep learning-based spam detection system using a Bidirectional LSTM neural network trained on the SMS Spam Collection dataset. Achieves **90%+ accuracy** with real-time predictions via a Flask web interface.

---

## Project Structure

```
spam-detector/
├── model.py               # Model training, evaluation, and prediction logic
├── app.py                 # Flask web server and API endpoints
├── download_dataset.py    # Automatic dataset downloader
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html         # Frontend HTML
├── static/
│   ├── style.css          # Styling
│   └── script.js          # Frontend logic
├── spam_model.keras        # Saved model (generated after training)
└── tokenizer.pkl           # Saved tokenizer (generated after training)
```

---

## Installation

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

```bash
python download_dataset.py
```

This downloads the **SMS Spam Collection** dataset (~500 KB) from the UCI ML Repository.

### 3. Train the model

```bash
python model.py
```

Training takes **2-5 minutes** on a CPU. The model will:
- Preprocess and tokenize all messages
- Apply class weights to handle imbalance (86% ham / 14% spam)
- Train a Bidirectional LSTM with early stopping
- Print accuracy, precision, recall, and F1-score on the test set
- Save `spam_model.keras` and `tokenizer.pkl`

Expected output:
```
Test Accuracy: ~98%
Classification Report:
              precision    recall  f1-score
    Not Spam       0.99      0.99      0.99
        Spam       0.97      0.96      0.96
```

### 4. Run the web app

```bash
python app.py
```

Open your browser and go to: **http://127.0.0.1:5000**

---

## API Usage

### POST `/predict`

**Request:**
```json
{
  "text": "WINNER!! You have been selected for a £900 prize reward. Call 09061701461 now!"
}
```

**Response:**
```json
{
  "label": "Spam",
  "confidence": 99.87,
  "spam_probability": 99.87
}
```

---

## Sample Test Messages

### Spam examples:
- `WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461.`
- `Congratulations! You've won a free iPhone. Click here to claim: www.freeprize.com/claim`
- `URGENT: Your account has been suspended. Verify now to avoid permanent ban. Click: http://verify-now.net`

### Not Spam (Ham) examples:
- `Hey, can we reschedule our meeting to 4pm tomorrow?`
- `Don't forget to pick up milk on your way home.`
- `The quarterly report is ready. I'll share it with you during the standup.`

---

## Model Architecture

```
Embedding (10000 vocab, 128 dims)
    |
Bidirectional LSTM (128 units, dropout=0.3)
    |
Bidirectional LSTM (64 units, dropout=0.3)
    |
Dense (64, relu, L2 regularization)
    |
Dropout (0.5)
    |
Dense (32, relu)
    |
Dropout (0.3)
    |
Dense (1, sigmoid)
```

- **Optimizer:** Adam
- **Loss:** Binary cross-entropy
- **Class weights:** Automatically computed to handle class imbalance
- **Early stopping:** Monitors validation accuracy with patience=5

---

## Dataset

**SMS Spam Collection** — UCI ML Repository
- 5,574 messages (4,827 ham, 747 spam)
- Source: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection

---

## Tech Stack

| Component  | Technology         |
|------------|--------------------|
| Model      | TensorFlow / Keras |
| Backend    | Flask              |
| Frontend   | HTML, CSS, JS      |
| Dataset    | SMS Spam Collection|
