import os
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from transformers import pipeline, AutoTokenizer
from pypdf import PdfReader
import re
import torch

# -----------------------------
# Flask App Setup
# -----------------------------
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# -----------------------------
# Model Configuration
# -----------------------------
MODEL_NAME = "facebook/bart-large-cnn"
MAX_MODEL_TOKENS = 1024
CHUNK_TOKEN_SIZE = 900
DEVICE = 0 if torch.cuda.is_available() else -1

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

summarizer = pipeline(
    "summarization",
    model=MODEL_NAME,
    tokenizer=tokenizer,
    device=DEVICE
)

# -----------------------------
# Helper Functions
# -----------------------------
def extract_clean_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + " "
    # Clean text
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(Back to.*?|Click here.*?|Page \d+)", "", text, flags=re.I)
    return text.strip()

def chunk_text_by_tokens(text):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks = []
    for i in range(0, len(tokens), CHUNK_TOKEN_SIZE):
        chunk_tokens = tokens[i:i + CHUNK_TOKEN_SIZE]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text)
    return chunks

def summarize_pdf(pdf_path):
    text = extract_clean_text(pdf_path)
    total_words = len(text.split())

    chunks = chunk_text_by_tokens(text)
    target_summary_words = total_words // 4
    words_per_chunk = max(50, target_summary_words // len(chunks))

    summaries = []
    for chunk in chunks:
        summary = summarizer(
            chunk,
            min_length=int(words_per_chunk * 0.9),
            max_length=int(words_per_chunk * 1.4),
            do_sample=False
        )[0]["summary_text"]
        summaries.append(summary)

    final_summary = " ".join(summaries)
    return final_summary

# -----------------------------
# Flask Routes
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    summary = None
    if request.method == "POST":
        if 'pdf_file' not in request.files:
            return render_template("index.html", summary="No file part")
        file = request.files['pdf_file']
        if file.filename == '':
            return render_template("index.html", summary="No selected file")
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            summary = summarize_pdf(filepath)
    return render_template("index.html", summary=summary)

if __name__ == "__main__":
    app.run(debug=True)
