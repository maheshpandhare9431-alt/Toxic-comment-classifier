import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# ✅ CLEAN FUNCTION
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text

# Load dataset
df = pd.read_csv("labeled_data.csv")
df = df[['tweet', 'class']].dropna()

# Apply cleaning
df['tweet'] = df['tweet'].apply(clean_text)

X = df['tweet']
y = df['class']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = Pipeline([
    ('tfidf', TfidfVectorizer(
        stop_words='english',
        max_features=15000,
        ngram_range=(1,2)
    )),
    ('clf', LogisticRegression(max_iter=2000))
])

# Train
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "toxic_model.pkl")

print("✅ Model trained & saved")

from sklearn.utils.class_weight import compute_class_weight
import numpy as np

classes = np.unique(y_train)
weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)

class_weights = dict(zip(classes, weights))