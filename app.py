from flask import Flask, render_template, request

from transformers import T5Tokenizer
from transformers import T5ForConditionalGeneration

from fuzzywuzzy import fuzz

import joblib

app = Flask(__name__)

# Load Classifier
classifier = joblib.load("model/classifier.pkl")

# Load Transformer Model
model_name = "t5-small"

tokenizer = T5Tokenizer.from_pretrained(model_name)

model = T5ForConditionalGeneration.from_pretrained(model_name)


def summarize_text(text):

    text = "summarize: " + text

    inputs = tokenizer.encode(
        text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    summary_ids = model.generate(
        inputs,
        max_length=120,
        min_length=50,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary


@app.route("/", methods=["GET", "POST"])
def home():

    summary = ""
    classification = ""
    similarity = 0
    input_text = ""

    if request.method == "POST":

        input_text = request.form["text"]

        summary = summarize_text(input_text)

        classification = classifier.predict(
            [input_text]
        )[0]

        similarity = fuzz.ratio(
            input_text,
            summary
        )

    return render_template(
        "index.html",
        summary=summary,
        classification=classification,
        similarity=similarity,
        input_text=input_text
    )


if __name__ == "__main__":
    app.run(debug=True)