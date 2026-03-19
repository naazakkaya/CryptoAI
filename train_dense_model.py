import pandas as pd
import numpy as np
import re
import pickle
import os
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# 1. LOAD & PARSE NEWS DATA
# --------------------------------------------------
print("Loading news data...")
NEWS_PATH = "haberler.txt"

if not os.path.exists(NEWS_PATH):
    print(f"Error: {NEWS_PATH} not found.")
    exit(1)

with open(NEWS_PATH, "r", encoding="utf-8") as f:
    raw_text = f.read()

# Split by separator "2.-->X.haber"
blocks = re.split(r"(?m)^\d+\.-->\d+\.haber\s*$", raw_text)
blocks = [b.strip() for b in blocks if b.strip()]

news_data = []
for b in blocks:
    lines = [ln.strip() for ln in b.split("\n") if ln.strip()]
    if len(lines) < 2:
        continue
    # Line 1: Date/Time (e.g. 20.06.2022 16:51)
    dt_str = lines[0]
    # Rest: Content - Simple cleaning
    text = " ".join(lines[1:]).lower() # Lowercase
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
    news_data.append({"datetime": dt_str, "text": text})

news_df = pd.DataFrame(news_data)

# Parse Dates
# Format appears to be DD.MM.YYYY HH:MM
news_df["datetime"] = pd.to_datetime(news_df["datetime"], format="%d.%m.%Y %H:%M", errors="coerce")
news_df = news_df.dropna(subset=["datetime"]).copy()
news_df["date"] = news_df["datetime"].dt.date

# Aggregate news per day (join all news text for the same day)
daily_news = news_df.groupby("date")["text"].apply(lambda x: " ".join(x)).reset_index()
print(f"Parsed {len(news_df)} news items, aggregated into {len(daily_news)} days.")

# --------------------------------------------------
# 2. LOAD & PREPARE PRICE DATA
# --------------------------------------------------
print("Loading price data...")
BTC_PATH = "daily-predict/btc.csv"
if not os.path.exists(BTC_PATH):
    print(f"Error: {BTC_PATH} not found.")
    exit(1)

btc = pd.read_csv(BTC_PATH)

# Parse Date (Assuming DD.MM.YYYY based on previous read)
btc["Tarih"] = pd.to_datetime(btc["Tarih"], dayfirst=True, errors="coerce").dt.date

# Parse Price ("20.572,3" -> 20572.3)
def parse_price(x):
    if pd.isna(x): return np.nan
    if isinstance(x, (int, float)): return float(x)
    x = str(x).replace(".", "").replace(",", ".")
    return float(x)

btc["Price"] = btc["Şimdi"].apply(parse_price)
btc = btc.dropna(subset=["Tarih", "Price"]).sort_values("Tarih")

# Labeling: If Next Day Price > Current Day Price => 1 (UP), else 0 (DOWN)
btc["NextPrice"] = btc["Price"].shift(-1)
btc["Target"] = (btc["NextPrice"] > btc["Price"]).astype(int)
btc = btc.dropna(subset=["NextPrice"])

print(f"Loaded {len(btc)} days of price data.")

# --------------------------------------------------
# 3. MERGE DATA
# --------------------------------------------------
# Merge on Date
merged = pd.merge(daily_news, btc, left_on="date", right_on="Tarih", how="inner")
print(f"Merged dataset size: {len(merged)} days.")

# --------------------------------------------------
# 4. VECTORIZE & BALANCE & TRAIN
# --------------------------------------------------
print("Vectorizing text (Bigrams, Top 5000)...")
# Improved: Unigrams + Bigrams, more features
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.9)
X = vectorizer.fit_transform(merged["text"])
y = merged["Target"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

# Balance Training Data with SMOTE
print("Balancing training data with SMOTE...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"Original Train shape: {y_train.shape}, Balanced Train shape: {y_train_res.shape}")

print("Training MLPClassifier (Deeper, Regularized)...")
# Deeper architecture, stronger regularization (alpha) to prevent overfitting to noise
mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    alpha=0.001,
    learning_rate_init=0.001,
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)

mlp.fit(X_train_res, y_train_res)

# Evaluate
preds = mlp.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"Test Accuracy: {acc:.4f}")
print(classification_report(y_test, preds))

# --------------------------------------------------
# 5. SAVE MODEL
# --------------------------------------------------
OUTPUT_PATH = "desktop-ui/models/dense_mlp_bundle.pkl"
print(f"Saving model to {OUTPUT_PATH}...")

bundle = {
    "model": mlp,
    "vectorizer": vectorizer,
    "type": "bundle" # Standard bundle type supported by app.py
}

with open(OUTPUT_PATH, "wb") as f:
    pickle.dump(bundle, f)

print("Done.")
