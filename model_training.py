import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.utils import resample
import joblib

# ================================
# 🔹 Step 1: Load dataset
# ================================
# Update your dataset file name if different
df = pd.read_csv("reviews.csv")

# Expect a column named 'text' or 'review' and a 'label' (0 = Real, 1 = Fake)
if "text" in df.columns:
    text_col = "text"
elif "review" in df.columns:
    text_col = "review"
else:
    raise ValueError("❌ Dataset must have a column named 'text' or 'review'.")

if "label" not in df.columns:
    raise ValueError("❌ Dataset must have a 'label' column (0 = Real, 1 = Fake).")

print("✅ Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")
print(df.head())

# ================================
# 🔹 Step 2: Text cleaning function
# ================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\@\w+|\#", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["cleaned_text"] = df[text_col].astype(str).apply(clean_text)

# ================================
# 🔹 Step 3: Handle class imbalance
# ================================
print("\nBefore balancing:")
print(df["label"].value_counts())

majority = df[df.label == 0]
minority = df[df.label == 1]

if len(minority) > 0 and len(majority) > 0:
    minority_upsampled = resample(
        minority,
        replace=True,
        n_samples=len(majority),
        random_state=42
    )
    df_balanced = pd.concat([majority, minority_upsampled])
else:
    df_balanced = df

print("\nAfter balancing:")
print(df_balanced["label"].value_counts())

# ================================
# 🔹 Step 4: TF-IDF Vectorization
# ================================
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(df_balanced["cleaned_text"])
y = df_balanced["label"]

# ================================
# 🔹 Step 5: Train-Test Split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")

# ================================
# 🔹 Step 6: Train Logistic Regression
# ================================
model = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)
model.fit(X_train, y_train)

# ================================
# 🔹 Step 7: Evaluate model
# ================================
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

print("\n✅ Model evaluation:")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ================================
# 🔹 Step 8: Save model & vectorizer
# ================================
joblib.dump(model, "fake_review_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print("\n💾 Model and vectorizer saved successfully!")

# ================================
# 🔹 Step 9: Test on few samples
# ================================
sample_reviews = [
    "This product is amazing! Totally worth every penny. Highly recommend!",
    "Worst item ever. Don't buy this, total waste of money.",
    "I love it! I got it for free but it's the best product ever!!!",
    "The packaging was okay, product quality decent for the price.",
    "Best product ever. Five stars. Highly recommended. Very good, very nice, very useful!"
]

sample_cleaned = [clean_text(r) for r in sample_reviews]
sample_vec = vectorizer.transform(sample_cleaned)
sample_preds = model.predict(sample_vec)
sample_probs = model.predict_proba(sample_vec)[:, 1]

print("\n🔍 Sample predictions:")
for review, label, prob in zip(sample_reviews, sample_preds, sample_probs):
    confidence = prob * 100 if label == 1 else (1 - prob) * 100
    pred_label = "Fake" if label == 1 else "Real"
    print(f"→ {review[:60]}... | Predicted: {pred_label} ({confidence:.2f}% confidence)")