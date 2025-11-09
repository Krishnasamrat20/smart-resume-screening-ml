import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Load data
df = pd.read_csv('data/resumes_dataset.csv')

X = df['Resume'] + " " + df['Job_Description']
y = df['Label']

# Vectorization
tfidf = TfidfVectorizer(stop_words='english', max_features=3000)
X_tfidf = tfidf.fit_transform(X)

# Train model
X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model and vectorizer
joblib.dump(model, 'app/model.pkl')
joblib.dump(tfidf, 'app/vectorizer.pkl')

print("✅ Model training complete and saved!")
