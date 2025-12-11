import os
from flask import Flask, request, render_template, jsonify, session
from werkzeug.utils import secure_filename
import PyPDF2
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import requests
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

app = Flask(__name__)
app.secret_key = "supersecretkey"

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise Exception("❌ OPENROUTER_API_KEY missing in .env")

# -------------------------
# RAG Components
# -------------------------
text_splitter = CharacterTextSplitter(
    separator="\n", chunk_size=2000, chunk_overlap=200, length_function=len
)

embedder = SentenceTransformer("all-MiniLM-L6-v2")

faiss_index = None
stored_chunks = []


def build_faiss_index(text):
    global faiss_index, stored_chunks
    stored_chunks = text_splitter.split_text(text)

    embeddings = embedder.encode(stored_chunks)
    dim = embeddings.shape[1]

    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(np.array(embeddings))


def retrieve_chunks(query, top_k=3):
    if faiss_index is None:
        return ""
    q_emb = embedder.encode([query])
    distances, indices = faiss_index.search(np.array(q_emb), top_k)
    return "\n\n".join(stored_chunks[i] for i in indices[0])


# ---------------------------
# LLM Wrapper
# ---------------------------
def call_llm(prompt):
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"}

    payload = {"model": "google/gemma-2-9b-it", "messages": [{"role": "user", "content": prompt}]}

    res = requests.post(url, headers=headers, json=payload)
    data = res.json()
    return data["choices"][0]["message"]["content"]


# --------------------------
# PDF TEXT EXTRACTION
# --------------------------
def extract_text(path):
    text = ""
    with open(path, "rb") as f:
        pdf = PyPDF2.PdfReader(f)
        for p in pdf.pages:
            t = p.extract_text()
            if t:
                text += t + "\n"
    return text.strip()


# --------------------------
# ROUTES
# --------------------------
@app.route("/")
def home():
    return render_template("index.html")


# --------------------------
# UPLOAD → SUMMARY PAGE
# --------------------------
@app.route("/upload", methods=["POST"])
def upload_file():
    file = request.files.get("file")
    if not file or not file.filename.lower().endswith(".pdf"):
        return render_template("index.html", error="Upload a valid PDF")

    path = os.path.join(UPLOAD_FOLDER, secure_filename(file.filename))
    file.save(path)

    text = extract_text(path)
    build_faiss_index(text)

    # Generate summary sections
    summary_prompt = f"""
Summarize the document into structured format:

1. Introduction
2. Main Content Summary
3. Objectives / Key Points

Document:
{text}
"""
    summary = call_llm(summary_prompt)

    session["chat"] = []  # Reset chat for new PDF

    return render_template("summary.html", summary=summary)


# --------------------------
# SUMMARY → Q&A PAGE
# --------------------------
@app.route("/ask", methods=["GET"])
def ask_page():
    return render_template("ask.html", chat=session.get("chat", []))


# --------------------------
# Q&A POST REQUEST
# --------------------------
@app.route("/ask", methods=["POST"])
def ask_question():
    data = request.get_json()
    question = data.get("query", "")

    if not question:
        return jsonify({"answer": "Ask something valid"})

    context = retrieve_chunks(question)

    prompt = f"""
You are a PDF RAG assistant. Answer only from the document.

Context:
{context}

Question:
{question}

Give clear, well-structured answer.
"""

    answer = call_llm(prompt)

    # Save history
    history = session.get("chat", [])
    history.append({"q": question, "a": answer})
    session["chat"] = history

    return jsonify({"answer": answer, "history": history})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
