import os
import re
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2

MAX_WORDS = 10000
MAX_LEN = 150
EMBEDDING_DIM = 128
EPOCHS = 30
BATCH_SIZE = 64
MODEL_PATH = "spam_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "url", text)
    text = re.sub(r"\b\d+\b", "num", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset():
    dataset_path = "SMSSpamCollection"
    if not os.path.exists(dataset_path):
        print("Dataset not found. Run download_dataset.py first.")
        raise FileNotFoundError(
            "SMSSpamCollection file not found. Run: python download_dataset.py"
        )

    df = pd.read_csv(
        dataset_path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="latin-1",
    )
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df["text"] = df["text"].apply(clean_text)
    return df


def build_model(vocab_size, embedding_dim, max_len):
    model = Sequential(
        [
            Embedding(vocab_size, embedding_dim, input_length=max_len),
            Bidirectional(LSTM(128, return_sequences=True, dropout=0.3)),
            Bidirectional(LSTM(64, dropout=0.3)),
            Dense(64, activation="relu", kernel_regularizer=l2(0.001)),
            Dropout(0.5),
            Dense(32, activation="relu"),
            Dropout(0.3),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
    )
    return model


def train():
    print("Loading dataset...")
    df = load_dataset()

    print(f"Dataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")

    X = df["text"].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining samples: {len(X_train)}, Test samples: {len(X_test)}")

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)

    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq = tokenizer.texts_to_sequences(X_test)

    X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN, padding="post", truncating="post")
    X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN, padding="post", truncating="post")

    class_weights_array = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights = {0: class_weights_array[0], 1: class_weights_array[1]}
    print(f"\nClass weights: {class_weights}")

    vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)
    model = build_model(vocab_size, EMBEDDING_DIM, MAX_LEN)
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print("\nTraining model...")
    history = model.fit(
        X_train_pad,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    print("\nEvaluating on test set...")
    y_pred_probs = model.predict(X_test_pad)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()

    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(
        classification_report(y_test, y_pred, target_names=["Not Spam", "Spam"])
    )

    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Tokenizer saved to: {TOKENIZER_PATH}")

    return model, tokenizer, history


def predict(text, model=None, tokenizer=None):
    if model is None:
        model = load_model(MODEL_PATH)
    if tokenizer is None:
        with open(TOKENIZER_PATH, "rb") as f:
            tokenizer = pickle.load(f)

    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")

    prob = float(model.predict(padded, verbose=0)[0][0])
    label = "Spam" if prob > 0.5 else "Not Spam"
    confidence = prob if prob > 0.5 else 1 - prob

    return {
        "label": label,
        "confidence": round(confidence * 100, 2),
        "spam_probability": round(prob * 100, 2),
    }


if __name__ == "__main__":
    train()
