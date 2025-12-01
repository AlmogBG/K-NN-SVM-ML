import pandas as pd
import re
import tkinter as tk
from tkinter import messagebox
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import text
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from KNN_IDMB import negation_words, negation_tagging

#  פונקציה לטעינת וניקוי הדאטה
def load_and_preprocess_data(file_path):
    data = pd.read_csv(file_path, sep='\t', header=None, names=['text', 'sentiment'])
    data = data[['text', 'sentiment']].dropna()

    def clean_text(txt):
        txt = re.sub(r"@\w+", "", txt)   # Remove mentions
        txt = re.sub(r"http\S+", "", txt)  # Remove URLs
        txt = re.sub(r"[^a-zA-Z\s]", "", txt)  # Keep only letters and spaces
        txt = re.sub(r"\s+", " ", txt).strip()  # Remove extra spaces
        txt = txt.lower()
        txt = negation_tagging(txt)           # הוספת סימון של שלילה
        return txt

    data['cleaned_text'] = data['text'].apply(clean_text)
    return data

# 2. פונקציה לאימון מודל SVM עם Hyperparameter Tuning (GridSearchCV)
def train_svm(file_path):
    # טוען ומנקה
    data = load_and_preprocess_data(file_path)
    X = data['cleaned_text']
    y = data['sentiment']

    # stopwords: הסרה של מילות שלילה מרשימת ברירת המחדל
    svmstopwords = list(set(text.ENGLISH_STOP_WORDS) - negation_words)

    # מחלקים דאטה ל-Train/Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=55)

    # Pipeline: TfidfVectorizer + LinearSVC
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=8000,
            stop_words=svmstopwords
        )),
        ('clf', LinearSVC())
    ])

    # הגדרת פרמטרים לחיפוש
    param_grid = {
        'clf__C': [0.01, 0.1, 1, 5],
        'clf__class_weight': [None, 'balanced'],
        'clf__max_iter': [1000, 3000, 5000, 7000]
    }

    # GridSearchCV על כל ה-Pipeline
    grid_search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=5,           # k-fold cross-validation
        n_jobs=-1,      # הפעלה מקבילית
        verbose=1
    )

    # חיפוש הפרמטרים הטובים
    grid_search.fit(X_train, y_train)

    print("Best Params:", grid_search.best_params_)

    # שומר את המודל הטוב ביותר
    best_model = grid_search.best_estimator_

    # בדיקה על X_test
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy after tuning: {accuracy * 100:.2f}%")

    # הוצאת הוקטורייזר והמודל מה-Pipeline הטוב ביותר
    best_vectorizer = best_model.named_steps['tfidf']
    best_svm = best_model.named_steps['clf']

    # שמירת הוקטורייזר והמודל כמו בקוד המקורי
    with open("svm_vectorizer.pkl", "wb") as f:
        pickle.dump(best_vectorizer, f)
    with open("svm_model.pkl", "wb") as f:
        pickle.dump(best_svm, f)

    print("✅ SVM (with best hyperparameters) and vectorizer saved successfully!")
    return best_vectorizer, best_svm

def main():
    file_path = 'twitterTrainSVM.txt'
    vectorizer, model = train_svm(file_path)

    # פונקציית חיזוי עם המודל והוקטורייזר
    def predict_sentiment_svm(text):
        # אותו ניקוי בסיסי
        cleaned_text = re.sub(r"[^a-zA-Z\s]", "", text).strip()
        cleaned_text = cleaned_text.lower()
        cleaned_text = negation_tagging(cleaned_text)
        # הפיכה לוקטור
        features = vectorizer.transform([cleaned_text])
        prediction = model.predict(features)[0]
        return prediction

    def on_submit(text_entry):
        user_text = text_entry.get()
        if not user_text.strip():
            messagebox.showwarning("Input Error", "Please enter a valid sentence.")
            return
        sentiment = predict_sentiment_svm(user_text)
        result_window(sentiment)

    def result_window(sentiment):
        result = tk.Toplevel()
        result.title("Sentiment Result")
        result.geometry("300x100")
        result_label = tk.Label(result, text=f"The sentiment is: {sentiment}", font=("Arial", 14))
        result_label.pack(pady=20)


if __name__ == "__main__":
    main()
