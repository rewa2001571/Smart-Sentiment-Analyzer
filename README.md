🎬# Smart_Sentiment_Analyzer
Smart Sentiment Analyzer This project is a complete Machine Learning pipeline and web application designed to classify user reviews into Positive, Neutral, or Negative categories.










📚This project is a complete Machine Learning pipeline and web application designed to classify user reviews into Positive, Neutral, or Negative categories.

1. Data Processing
The system utilizes a Yelp review dataset. A preprocessing script () transforms numerical ratings into categorical sentiment labels and prepares the text for analysis.create_yelp_sentiment_dataset.py

2. Machine Learning Pipeline
Vectorization: Text is converted into numerical features using TF-IDF (Term Frequency-Inverse Document Frequency), capturing both individual words and two-word phrases (bigrams).

Classification: A Logistic Regression model is trained with balanced class weights to ensure high accuracy across all sentiment types.

Storage: The trained model and vectorizer are serialized as files for efficient deployment..pkl

3. Application Deployment
The project features a professional web interface built with Streamlit (). It includes:app.py

Real-time NLP: Dynamic text cleaning (removing stopwords and special characters) before prediction.

Interactive UI: A modern dashboard for users to input custom text and receive instant sentiment analysis results.

4. Technical Stack
Language: Python

Libraries: Scikit-learn (ML), NLTK (NLP), Pandas (Data), Streamlit (Frontend).
