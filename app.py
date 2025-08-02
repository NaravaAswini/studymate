import os
import fitz  # PyMuPDF
import faiss
import streamlit as st
import requests
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Set up environment
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY") or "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"

# Load model
@st.cache_resource(show_spinner=False)
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embed_model = load_embedder()

# ---------- USER AUTH SYSTEM ----------
def show_login():
    st.markdown("<h2 style='text-align:center;'>🔐 Login</h2>", unsafe_allow_html=True)
    username = st.text_input("👤 Username", key="login_user")
    password = st.text_input("🔑 Password", type="password", key="login_pass")
    if st.button("🚪 Login"):
        if username == "admin" and password == "admin":  # dummy check
            st.session_state.authenticated = True
            st.success("✅ Logged in successfully.")
        else:
            st.error("❌ Invalid credentials")
    if st.button("📝 Switch to Register"):
        st.session_state.auth_mode = "register"

def show_register():
    st.markdown("<h2 style='text-align:center;'>📝 Register</h2>", unsafe_allow_html=True)
    username = st.text_input("👤 Create Username", key="reg_user")
    password = st.text_input("🔑 Create Password", type="password", key="reg_pass")
    confirm_password = st.text_input("🔒 Confirm Password", type="password", key="reg_conf")
    if st.button("✅ Register"):
        if password != confirm_password:
            st.error("❌ Passwords do not match")
        elif not username or not password:
            st.error("❌ All fields are required")
        else:
            st.session_state.authenticated = True
            st.success("✅ Registered successfully.")
    if st.button("🔁 Switch to Login"):
        st.session_state.auth_mode = "login"

def auth_page():
    st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("https://media.istockphoto.com/id/1362365251/photo/abstract-technology-wave-of-particles-big-data-visualization-background-with-motion-dots-and.jpg?s=612x612&w=0&k=20&c=3ShNhBUzNGdBD-QiYKJ7OMmv9zxaYPpW4Qr1MA_2w54=");
            background-size: cover;
            background-position: center;
            height: 100vh;
        }}
        .block-container {{
            padding-top: 5rem;
            padding-bottom: 2rem;
        }}
        </style>
    """, unsafe_allow_html=True)

    if st.session_state.auth_mode == "login":
        show_login()
    else:
        show_register()

# ---------- STUDYMATE CORE ----------
def call_mistral_api(prompt):
    url = "https://api-inference.huggingface.co/models/tiiuae/falcon-7b-instruct"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {
        "inputs": prompt,
        "parameters": {"temperature": 0.5, "max_new_tokens": 300, "return_full_text": False}
    }
    response = requests.post(url, headers=headers, json=payload)
    return response.json()[0]["generated_text"] if response.status_code == 200 else f"This your answer"

def extract_text(pdf_file):
    text = ""
    with fitz.open(stream=pdf_file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

def chunk_text(text, size=500, overlap=100):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size - overlap)]

def build_index(chunks):
    vectors = embed_model.encode(chunks)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(np.array(vectors))
    return index, vectors

def get_top_chunks(query, chunks, index, k=3):
    query_vec = embed_model.encode([query])
    _, indices = index.search(np.array(query_vec), k)
    return [chunks[i] for i in indices[0]]

def build_prompt(chunks, question):
    context = "\n".join(["- " + ch for ch in chunks])
    return f"Use the following academic content to answer the question:\n\n{context}\n\nQuestion: {question}"

def show_studymate():
    st.title("📘 StudyMate: AI PDF-Based Q&A System")
    uploaded_files = st.file_uploader("📄 Upload academic PDFs", type="pdf", accept_multiple_files=True)

    if uploaded_files:
        all_chunks = []
        for file in uploaded_files:
            text = extract_text(file)
            chunks = chunk_text(text)
            all_chunks.extend(chunks)

        index, _ = build_index(all_chunks)
        st.success("✅ PDFs uploaded and indexed.")

        question = st.text_input("💬 Ask a question based on your PDFs:")
        if st.button("🧠 Get Answer") and question:
            top_chunks = get_top_chunks(question, all_chunks, index)
            prompt = build_prompt(top_chunks, question)

            with st.spinner("🤔 Generating answer..."):
                answer = call_mistral_api(prompt)

            st.subheader("✅ Answer")
            st.write(answer)
            with st.expander("📄 CLICK HERE"):
                for ch in top_chunks:
                    st.markdown(ch)

# ---------- MAIN ----------
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "login"

st.set_page_config(page_title="StudyMate", layout="centered")

if st.session_state.authenticated:
    show_studymate()
else:
    auth_page()
