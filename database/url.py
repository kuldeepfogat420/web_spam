import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer

# Load dataset (make sure url_dataset.csv is in the same directory)
url_dataset = pd.read_csv('url_dataset.csv')

cv = CountVectorizer()
X = cv.fit_transform(url_dataset['url'].astype(str))
y = np.array(url_dataset['label'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

# Optional: you can print accuracy for debugging
# print("URL model accuracy:", lr.score(X_test, y_test))

def test_model(input_url: str):
    input_url = str(input_url)
    input_data = cv.transform([input_url])
    return int(lr.predict(input_data)[0])

    