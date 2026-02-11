# 1️⃣ Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# 2️⃣ Load Dataset
df = pd.read_csv(r"C:\Users\mahes\OneDrive\Desktop\NLP MiniProject\labeled_data.csv")

# 3️⃣ Keep Required Columns
df = df[['tweet', 'class']]

# 4️⃣ Remove Null Values
df = df.dropna()

# 5️⃣ Define Features & Target
X = df['tweet']
y = df['class']

# 6️⃣ Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7️⃣ Create Pipeline (TF-IDF + Logistic Regression)
model = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_features=10000)),
    ('clf', LogisticRegression(max_iter=1000))
])

# 8️⃣ Train Model
model.fit(X_train, y_train)

# 9️⃣ Predictions
y_pred = model.predict(X_test)

# 🔟 Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
import joblib

# Save the model
joblib.dump(model, "toxic_model.pkl")

print("Model saved successfully!")
