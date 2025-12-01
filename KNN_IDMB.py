import re
import tkinter as tk
from tkinter import messagebox
from sklearn.feature_extraction import text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import spacy
import pickle
import string
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

negation_words = {
    "not", "never", "no", "none", "cannot", "can't", "dont", "doesnt",
    "didnt", "won't", "wouldn't", "couldn't", "shouldn't", "ain't"
}

def negation_tagging(text):
    """
    מזהה מילים שליליות ומוסיף תחילית NOT_ לכל מילה שאחריה,
    עד שמגיעים לסימן פיסוק או עד סוף המשפט.
    """
    tokens = text.split()
    result_tokens = []
    negate = False

    for token in tokens:
        # ננקה מעט פיסוק
        clean_token = token.strip(string.punctuation).lower()

        if clean_token in negation_words:
            # אם נתקלנו במילת שלילה, נפעיל 'מצב negate'
            negate = True
            result_tokens.append(clean_token)
        else:
            if negate:
                # נוסיף תחילית NOT_
                result_tokens.append("NOT_" + clean_token)
            else:
                result_tokens.append(clean_token)

        if any(p in token for p in [".", ",", "!", "?", ";"]):
            negate = False

    # מחזירים מחרוזת מעודכנת
    return " ".join(result_tokens)

class VaderTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        for text in X:
            # מפיק ציון רגש עבור המשפט
            vs = self.analyzer.polarity_scores(text)
            # ניקח את ארבעת הערכים הבסיסיים: neg, neu, pos, compound
            row = [vs['neg'], vs['neu'], vs['pos'], vs['compound']]
            features.append(row)

        return np.array(features)
# 🟢 1. טעינת הנתונים מהקובץ
file_path ='imdb_labelled.txt'
df = pd.read_csv(file_path, delimiter="\t", names=["text", "sentiment"])  # קובץ מופרד בטאב

# המרת התוויות לקטגוריות טקסטואליות (כעת כולל 'neutral')
df["sentiment"] = df["sentiment"].map({0: "negative", 1: "positive", 2: "neutral"})

# טעינת מודל עיבוד שפה טבעית של spaCy
nlp = spacy.load("en_core_web_sm")

# 🟢 2. פונקציה לניקוי ולמטיזציה של הטקסט
def clean_and_lemmatize_text(text):
    text = str(text).lower()  # המרה לאותיות קטנות
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)  # הסרת קישורים
    text = re.sub(r'@\w+|\#', '', text)  # הסרת אזכורים
    text = re.sub(r'[^\w\s]', '', text)  # הסרת סימני פיסוק
    text = re.sub(r'\d+', '', text)  # הסרת מספרים

    # 🔹 1. ביצוע negation tagging
    text = negation_tagging(text)

    # 🔹 2. כעת נבצע למטיזציה דרך spaCy
    doc = nlp(text)
    lemmas = []
    for token in doc:
        # חשוב לא להסיר מילים "negation" או "NOT_*" כ-stopwords
        # אז נוודא שאנו בודקים זאת בזהירות:
        if not (token.is_stop and token.text.lower() not in negation_words):
            lemmas.append(token.lemma_)

    return " ".join(lemmas)

    # מחלקה לניקוי טקסטים
class TextPreprocessor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
         return self

    def transform(self, X):
        return [clean_and_lemmatize_text(text) for text in X]

    # 🟢 3. הכנת הנתונים
df.dropna(inplace=True)  # מחיקת שורות עם ערכים חסרים
X = df['text']
y = df['sentiment']
knnstopwords=list(set(text.ENGLISH_STOP_WORDS) - negation_words)
 # 🟢 4. יצירת מודל K-NN עם TF-IDF
model_pipeline = Pipeline([
     ('preprocess', TextPreprocessor()),  # ניקוי מתקדם
     ("features", FeatureUnion([
        ('tfidf', TfidfVectorizer(max_features=7000, stop_words=knnstopwords, ngram_range=(1, 3), sublinear_tf=True)),
        ("vader", VaderTransformer())
        ])),
     ('knn', KNeighborsClassifier(n_neighbors=29, metric='cosine', weights='uniform'))  # שימוש ב-Weighted K-NN
    ])

# 🟢 5. חלוקה לסט אימון ובדיקה
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=100)

# אימון המודל
model_pipeline.fit(X_train, y_train)

# חיזוי על קבוצת הבדיקה
y_pred = model_pipeline.predict(X_test)

# חישוב דיוק המודל
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy of optimized K-NN model with neutral sentiment: {accuracy * 100:.2f}%")


# שמירת המודל המאומן לקובץ
with open("knn_model.pkl", "wb") as f:
   pickle.dump(model_pipeline, f)

print("✅ K-NN model saved successfully!")

# 🟢 6. פונקציה לחיזוי רגש מתוך טקסט
def predict_sentiment_knn(text_entry):
    user_input = text_entry.get("1.0", tk.END).strip()
    if not user_input:
        messagebox.showerror("Error", "Please enter text.")
        return

    prediction = model_pipeline.predict([user_input])[0]

    messagebox.showinfo("Sentiment Prediction", f"The predicted sentiment is: {prediction}")


