import tkinter as tk
from tkinter import messagebox, ttk
from PIL import Image, ImageTk
import os
import pickle
from KNN_IDMB import TextPreprocessor

# פונקציות לחיזוי
def predict_sentiment_knn(text):
    with open("knn_model.pkl", "rb") as f:
        knn_model = pickle.load(f)
    return knn_model.predict([text])[0]  # שימוש במודל K-NN

def predict_sentiment_svm(text):
    with open("svm_model.pkl", "rb") as f:
        svm_model = pickle.load(f)

    with open("svm_vectorizer.pkl", "rb") as f:
        svm_vectorizer = pickle.load(f)
    transformed_text = svm_vectorizer.transform([text])
    return svm_model.predict(transformed_text)[0]  # שימוש במודל SVM


# פונקציה לעדכון תמונת הרקע בהתאם לאלגוריתם שנבחר
def update_background():
    selected_algorithm = algorithm_var.get()
    image_path = ""

    if selected_algorithm == "K-NN":
        image_path = "knn.webp"
    elif selected_algorithm == "SVM":
        image_path = "svm.webp"
    elif selected_algorithm == "Both":
        image_path = "both.webp"

    if os.path.exists(image_path):
        bg_image = Image.open(image_path)
        bg_image = bg_image.resize((600, 400))
        bg_photo = ImageTk.PhotoImage(bg_image)
        bg_label.config(image=bg_photo)
        bg_label.image = bg_photo


# פונקציה לחיזוי רגש מהמשפט שהוזן
def analyze_sentiment():
    text = text_entry.get("1.0", tk.END).strip()
    if not text:
        messagebox.showerror("Error", "Please enter text.")
        return

    selected_algorithm = algorithm_var.get()
    result = ""

    if selected_algorithm == "K-NN":
        result = predict_sentiment_knn(text)
    elif selected_algorithm == "SVM":
        result = predict_sentiment_svm(text)
    elif selected_algorithm == "Both":
        result_knn = predict_sentiment_knn(text)
        result_svm = predict_sentiment_svm(text)
        result = f"K-NN: {result_knn}\nSVM: {result_svm}"

    messagebox.showinfo("Sentiment Analysis Result", f"The sentiment is:\n{result}")

if __name__ == "__main__":

    #  חלון ראשי
    root = tk.Tk()
    root.title("Sentiment Analysis - Choose Algorithm")
    root.geometry("600x500")

    default_bg = "default.webp"
    bg_image = Image.open(default_bg)
    bg_image = bg_image.resize((600, 400))
    bg_photo = ImageTk.PhotoImage(bg_image)
    bg_label = tk.Label(root, image=bg_photo)
    bg_label.place(x=0, y=0, relwidth=1, relheight=1)

    tk.Label(root, text="Choose Algorithm:", font=("Arial", 12, "bold")).pack(pady=5)

    # תיבת בחירה של האלגוריתם
    algorithm_var = tk.StringVar(value="*")
    algorithm_menu = ttk.Combobox(root, textvariable=algorithm_var, values=["K-NN", "SVM", "Both"], state="readonly")
    algorithm_menu.pack(pady=5)
    algorithm_menu.bind("<<ComboboxSelected>>", lambda e: update_background())

    # תיבת טקסט להזנת משפט
    tk.Label(root, text="Enter your text:", font=("Arial", 12)).pack(pady=5)
    text_entry = tk.Text(root, height=5, width=50)
    text_entry.pack(pady=5)

    # כפתור לניתוח הרגש
    analyze_button = tk.Button(root, text="Analyze Sentiment", font=("Arial", 12), command=analyze_sentiment)
    analyze_button.pack(pady=10)

    # הרצת ה-GUI
    root.mainloop()
