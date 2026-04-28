import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib
import os

# 1. Load the cleaned data
df = pd.read_csv('dataset/cleaned_reviews.csv')

# 2. Define Features and Target
# 'Review Text' is our input, 'Recommended IND' is our binary label
X = df['Review Text']
y = df['Recommended IND']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Build the Pipeline
# ngram_range=(1, 2) is the "Secret Sauce" here. 
# It allows the model to see "not" and "good" as "not good".
model_pipeline = Pipeline([
    ('vectorizer', CountVectorizer(ngram_range=(1, 2), stop_words='english')),
    ('classifier', MultinomialNB())
])

# 4. Train
print("Training Naive Bayes model...")
model_pipeline.fit(X_train, y_train)

# 5. Evaluate
predictions = model_pipeline.predict(X_test)
print(classification_report(y_test, predictions))

# 6. Save the model
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(model_pipeline, 'models/nb_sentiment_model.pkl')
print("Model saved to models/nb_sentiment_model.pkl")