from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load saved model
model = joblib.load("toxic_model.pkl")

label_map = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    comment = request.form["comment"]
    prediction = model.predict([comment])
    result = label_map[prediction[0]]
    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
