from flask import Flask, render_template, request
import joblib
import os
import re
import string

app = Flask(__name__)

# Load model and TF-IDF vectorizer
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR,"fake_news_model.pkl"))
tfidf = joblib.load(os.path.join(BASE_DIR,"tfidf_vectorizer.pkl"))


# Same cleaning function used in your notebook
def clean_text(text):
    text = text.lower()
    text = re.sub(r"https+|www\s+|https\s+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":

        # Get news from the input box
        news = request.form["news"]

        # Clean the news
        cleaned_news = clean_text(news)

        # Convert to TF-IDF
        news_tfidf = tfidf.transform([cleaned_news])

        # Predict
        result = model.predict(news_tfidf)[0]

        # 0 = Fake, 1 = Real
        if result == 0:
            prediction = "FAKE NEWS"
        else:
            prediction = "REAL NEWS"

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)