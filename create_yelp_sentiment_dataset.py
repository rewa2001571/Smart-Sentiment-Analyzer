import pandas as pd

# --------------------------------------------------
# Load raw Yelp dataset
# --------------------------------------------------
df = pd.read_csv("data/yelp_raw_train.csv")

print("Raw dataset shape:", df.shape)
print(df.head())

# --------------------------------------------------
# Map Yelp labels to sentiment classes
# 0–1 → Negative
# 2   → Neutral
# 3–4 → Positive
# --------------------------------------------------
def map_sentiment(label):
    if label <= 1:
        return "Negative"
    elif label == 2:
        return "Neutral"
    else:
        return "Positive"

df["sentiment"] = df["label"].apply(map_sentiment)

# --------------------------------------------------
# Rename text column to clean_text
# (actual text cleaning will be done during training)
# --------------------------------------------------
df["clean_text"] = df["text"]

# --------------------------------------------------
# Keep only required columns
# --------------------------------------------------
final_df = df[["clean_text", "sentiment"]]

print("\nFinal dataset preview:")
print(final_df.head())

print("\nClass distribution:")
print(final_df["sentiment"].value_counts())

# --------------------------------------------------
# Save final dataset
# --------------------------------------------------
final_df.to_csv("data/yelp_sentiment_final.csv", index=False)

print("\n✅ Final dataset saved as data/yelp_sentiment_final.csv")
