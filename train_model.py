import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression

# --------------------------------------------------
# Load dataset
# --------------------------------------------------
# Make sure this path exists
df = pd.read_csv("data/yelp_sentiment_final.csv")

print("Dataset loaded:", df.shape)
print(df["sentiment"].value_counts())

X = df["clean_text"]
y = df["sentiment"]

# --------------------------------------------------
# Train / Test split (80% train, 20% test)
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# TF-IDF Vectorization
# --------------------------------------------------
vectorizer = TfidfVectorizer(
    max_features=8000,
    ngram_range=(1, 2),
    min_df=2,
    stop_words="english"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# --------------------------------------------------
# Train Logistic Regression model
# --------------------------------------------------
model = LogisticRegression(
    max_iter=2000,
    solver="lbfgs",
    class_weight="balanced"
)

model.fit(X_train_vec, y_train)

# --------------------------------------------------
# Evaluate model
# --------------------------------------------------
y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation")
print("----------------")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --------------------------------------------------
# Save trained model and vectorizer
# --------------------------------------------------
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\n✅ Model training completed")
print("✅ sentiment_model.pkl saved")
print("✅ tfidf_vectorizer.pkl saved")

#python train_model.py
