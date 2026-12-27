# Smart Sentiment Analyzer

**Natural Language Processing · Machine Learning · Interactive Web Application**

An end-to-end academic prototype that converts user reviews into sentiment insights. It classifies English text as **positive, neutral, or negative** and presents predictions and class probabilities through an interactive Streamlit interface.

> First-year academic project — a selected sample of foundational AI development, not the full extent of my current capabilities.

![Application overview](home.png)

## What it demonstrates

- Text preprocessing and transformation of Yelp review ratings into sentiment labels.
- TF-IDF feature engineering with unigrams and bigrams (up to 8,000 features).
- Logistic Regression with balanced class weights; stratified 80/20 train–test split.
- Evaluation using accuracy and a classification report.
- Serialized model and vectorizer for interactive inference in Streamlit.

## Application workflow

Review text → preprocessing → TF-IDF → trained classifier → sentiment and class probabilities

| Example reviews | Text input |
|---|---|
| ![Examples](example-reviews.png) | ![Input](text-input.png) |
| **Positive classification** | **Negative classification** |
| ![Positive](positive-analysis.png) | ![Negative](negative-analysis.png) |
| **Positive probabilities** | **Negative probabilities** |
| ![Positive probabilities](positive-probabilities.png) | ![Negative probabilities](negative-probabilities.png) |
| **System workflow** | **Assistant interface** |
| ![Workflow](workflow.png) | <img src="assistant.png" alt="Assistant interface" width="240"> |

## Technical stack

Python · scikit-learn · pandas · NLTK · joblib · Streamlit

## Repository guide

| File | Purpose |
|---|---|
| `app.py` | Streamlit application and inference interface |
| `create_yelp_sentiment_dataset.py` | Dataset preparation |
| `train_model.py` | Training, evaluation and artifact generation |
| `sentiment_model.pkl` | Trained classifier |
| `tfidf_vectorizer.pkl` | Fitted feature extractor |

## Running the prototype

Install the Python libraries listed above in a virtual environment, then run:

```bash
streamlit run app.py
```

The saved model and vectorizer are included. Retraining requires the prepared Yelp dataset at `data/yelp_sentiment_final.csv`; it is not included in this repository. The model can struggle with sarcasm, ambiguity and very short text. No production accuracy or deployment claim is made.

---
Developed by **Rewa Yones** · Artificial Intelligence undergraduate
