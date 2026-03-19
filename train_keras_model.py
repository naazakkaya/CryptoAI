import pandas as pd
import numpy as np
import re
import pickle
import os
import sys

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
NEWS_PATH = "haberler.txt"
BTC_PATH = "daily-predict/btc.csv"
MODEL_DIR = "desktop-ui/models"
H5_FILENAME = "dense_nn_model.h5"
BUNDLE_FILENAME = "dense_nn_bundle.pkl"
VECTORIZER_FILENAME = "dense_nn_vectorizer.pkl"

def train_and_save():
    print("--- Starting Keras/TF Training Script ---")
    
    # 1. Check TF Availability
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout
        from tensorflow.keras.optimizers import Adam
        print(f"TensorFlow Version: {tf.__version__}")
    except ImportError as e:
        print("CRITICAL ERROR: TensorFlow is not installed or cannot be imported.")
        print(e)
        sys.exit(1)
    except Exception as e:
        print(f"CRITICAL ERROR: TensorFlow import failed (likely Segfault/Crash). {e}")
        sys.exit(1)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    # 2. Load & Parse News
    print("Loading news data...")
    if not os.path.exists(NEWS_PATH):
        print(f"Error: {NEWS_PATH} not found.")
        sys.exit(1)

    with open(NEWS_PATH, "r", encoding="utf-8") as f:
        raw_text = f.read()

    blocks = re.split(r"(?m)^\d+\.-->\d+\.haber\s*$", raw_text)
    news_data = []
    for b in blocks:
        lines = [ln.strip() for ln in b.split("\n") if ln.strip()]
        if len(lines) < 2: continue
        news_data.append({"datetime": lines[0], "text": " ".join(lines[1:]).lower()})

    news_df = pd.DataFrame(news_data)
    news_df["datetime"] = pd.to_datetime(news_df["datetime"], format="%d.%m.%Y %H:%M", errors="coerce")
    news_df = news_df.dropna(subset=["datetime"])
    news_df["date"] = news_df["datetime"].dt.date
    daily_news = news_df.groupby("date")["text"].apply(lambda x: " ".join(x)).reset_index()

    # 3. Load Price
    print("Loading price data...")
    btc = pd.read_csv(BTC_PATH)
    btc["Tarih"] = pd.to_datetime(btc["Tarih"], dayfirst=True, errors="coerce").dt.date
    
    def parse_price(x):
        if isinstance(x, (int, float)): return float(x)
        return float(str(x).replace(".", "").replace(",", "."))
        
    btc["Price"] = btc["Şimdi"].apply(parse_price)
    btc = btc.sort_values("Tarih")
    btc["Target"] = (btc["Price"].shift(-1) > btc["Price"]).astype(int)
    btc = btc.dropna(subset=["Target"])

    # 4. Merge
    merged = pd.merge(daily_news, btc, left_on="date", right_on="Tarih", how="inner")
    print(f"Dataset Size: {len(merged)} samples")

    # 5. Vectorize
    print("Vectorizing...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X = vectorizer.fit_transform(merged["text"]).toarray() # Keras needs dense array
    y = merged["Target"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 6. Build Keras Model
    print("Building Keras Model...")
    model = Sequential([
        Dense(128, input_dim=X_train.shape[1], activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])

    model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])

    # 7. Train
    print("Training...")
    model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), verbose=1)

    # 8. Save Artifacts
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    # Save H5
    h5_path = os.path.join(MODEL_DIR, H5_FILENAME)
    print(f"Saving H5 model to {h5_path}...")
    model.save(h5_path)

    # Save Vectorizer
    vec_path = os.path.join(MODEL_DIR, VECTORIZER_FILENAME)
    print(f"Saving Vectorizer to {vec_path}...")
    with open(vec_path, "wb") as f:
        pickle.dump(vectorizer, f)

    # Save Bundle Pointer
    bundle_path = os.path.join(MODEL_DIR, BUNDLE_FILENAME)
    print(f"Saving Bundle to {bundle_path}...")
    bundle_data = {
        "type": "dense_nn_tf", # Matches app.py logic
        "model_path": H5_FILENAME,
        "vectorizer_path": VECTORIZER_FILENAME
    }
    with open(bundle_path, "wb") as f:
        pickle.dump(bundle_data, f)

    print("SUCCESS: Model creation complete.")

if __name__ == "__main__":
    train_and_save()
