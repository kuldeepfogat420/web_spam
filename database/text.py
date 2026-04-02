import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import re

# Load dataset (make sure text_dataset.csv is in the same directory)
text_dataset = pd.read_csv('text_dataset.csv')

cv = CountVectorizer(stop_words='english')
X = cv.fit_transform(text_dataset['text'].astype(str))
y = np.array(text_dataset['label'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Optional: you can print accuracy for debugging
# print("Text model accuracy:", model.score(X_test, y_test))

def preprocess_text(text: str) -> str:
    text = str(text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = text.lower()
    return text


def predict_text(input_text: str):
    preprocessed = preprocess_text(input_text)
    input_data = cv.transform([preprocessed])
    return int(model.predict(input_data)[0])

