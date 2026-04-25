from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

# Load trained model
model = joblib.load("toxic_model.pkl")

# Label mapping
label_map = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

# ✅ Text cleaning function (same as training)
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    comment = request.form["comment"]

    # ✅ Clean input
    comment = clean_text(comment)

    # Model prediction
    prediction = model.predict([comment])[0]

    # 🔥 Smart rule-based correction
    if "hate" in comment:
        result = "Hate Speech"
    elif any(word in comment for word in ["stupid", "idiot", "dumb"]):
        result = "Offensive Language"
    else:
        result = label_map[prediction]

    return render_template("index.html", prediction=result)

# Run app
if __name__ == "__main__":
    app.run(debug=True)