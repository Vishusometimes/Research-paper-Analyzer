# streamlit_research_paper_analyzer.py
# Single-file Streamlit app that accepts many file types:
# PDF, TXT, DOCX, PPTX, HTML/MD, and images (OCR via pytesseract if available).
#
# Core features (lazy-loaded):
# - Text extraction from many file types
# - Chunking
# - Summarization (transformers)
# - Keyword extraction (yake)
# - Semantic search (sentence-transformers)
# - QA (transformers)
# Keep this file minimal; install optional deps only if you use the related features.

import streamlit as st
from io import BytesIO
import re
import os

st.set_page_config("Research Paper Analyzer — General File Support", layout="wide")
st.title("📄 Research Paper Analyzer — Multi-file support")
st.write("Upload a file (PDF, DOCX, PPTX, TXT, HTML/MD, image) and analyze its contents.")

# ---------------------------
# Utilities: text extraction
# ---------------------------
@st.cache_data(show_spinner=False)
def chunk_text(text: str, max_chars: int = 1500):
    if not text:
        return []
    sentences = re.split(r'(?<=[\.\!\?])\s+', text)
    chunks, current, length = [], [], 0
    for s in sentences:
        if length + len(s) + 1 > max_chars and current:
            chunks.append(" ".join(current))
            current, length = [s], len(s)
        else:
            current.append(s)
            length += len(s) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks

def extract_text_from_pdf_bytes(b: bytes):
    try:
        import PyPDF2
        from io import BytesIO
        reader = PyPDF2.PdfReader(BytesIO(b))
        pages = []
        for p in reader.pages:
            try:
                pages.append(p.extract_text() or "")
            except Exception:
                pages.append("")
        return "\n\n".join(pages)
    except Exception as e:
        return ""

def extract_text_from_docx_bytes(b: bytes):
    try:
        from docx import Document
        doc = Document(BytesIO(b))
        paras = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paras)
    except Exception:
        return ""

def extract_text_from_pptx_bytes(b: bytes):
    try:
        from pptx import Presentation
        prs = Presentation(BytesIO(b))
        texts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    if shape.text and shape.text.strip():
                        texts.append(shape.text)
        return "\n\n".join(texts)
    except Exception:
        return ""

def extract_text_from_html_bytes(b: bytes):
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(b, "html.parser")
        # remove script/style
        for s in soup(["script", "style"]):
            s.decompose()
        text = soup.get_text(separator="\n")
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        return "\n\n".join(lines)
    except Exception:
        return b.decode(errors="ignore") if isinstance(b, (bytes, bytearray)) else str(b)

def extract_text_from_image_bytes(b: bytes):
    # Requires pillow and pytesseract. Tesseract (system) must be installed for OCR.
    try:
        from PIL import Image
        import pytesseract
        img = Image.open(BytesIO(b)).convert("RGB")
        text = pytesseract.image_to_string(img)
        return text
    except Exception as e:
        return ""

def extract_text_from_bytes(filename: str, b: bytes):
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf_bytes(b)
    if name.endswith(".docx"):
        return extract_text_from_docx_bytes(b)
    if name.endswith(".pptx") or name.endswith(".ppt"):
        return extract_text_from_pptx_bytes(b)
    if name.endswith(".txt"):
        try:
            return b.decode('utf-8')
        except Exception:
            return b.decode('latin-1', errors='ignore')
    if name.endswith(".html") or name.endswith(".htm") or name.endswith(".md"):
        return extract_text_from_html_bytes(b)
    # common image extensions
    if name.endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif")):
        return extract_text_from_image_bytes(b)
    # fallback: try to decode as text
    try:
        return b.decode('utf-8')
    except Exception:
        try:
            return b.decode('latin-1')
        except Exception:
            return ""

# ---------------------------
# Lazy model loaders
# ---------------------------
@st.cache_resource
def load_summarizer(model_name="facebook/bart-large-cnn"):
    try:
        from transformers import pipeline
        return pipeline("summarization", model=model_name)
    except Exception:
        return None

@st.cache_resource
def load_qa(model_name="distilbert-base-uncased-distilled-squad"):
    try:
        from transformers import pipeline
        return pipeline("question-answering", model=model_name, tokenizer=model_name)
    except Exception:
        return None

@st.cache_resource
def load_embedder(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name)
    except Exception:
        return None

@st.cache_data(show_spinner=False)
def extract_keywords_yake(text: str, max_keywords: int = 20):
    try:
        import yake
        kw = yake.KeywordExtractor(lan="en", n=3, top=max_keywords)
        return kw.extract_keywords(text)
    except Exception:
        return []

# ---------------------------
# Small helpers
# ---------------------------
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def embed_texts(embedder, texts):
    if embedder is None or not texts:
        return np.zeros((len(texts), 384))
    return embedder.encode(texts, convert_to_numpy=True)

def semantic_search(query, chunks, embeddings, embedder, top_k=5):
    if embedder is None or not chunks:
        return []
    q_emb = embedder.encode([query], convert_to_numpy=True)
    sims = cosine_similarity(q_emb, embeddings)[0]
    idx = np.argsort(-sims)[:top_k]
    return [(int(i), float(sims[i]), chunks[i]) for i in idx]

# ---------------------------
# Streamlit UI
# ---------------------------
with st.sidebar:
    st.header("Settings")
    max_chunk_chars = st.slider("Max chunk characters", 500, 3000, 1500, 100)
    top_k = st.slider("Top K (semantic search / QA contexts)", 1, 10, 5)
    run_load_models = st.button("Load models now (slow)")

uploaded = st.file_uploader("Upload any file (PDF, DOCX, PPTX, TXT, HTML, images...)",
                            type=None, accept_multiple_files=False)

if uploaded:
    raw = uploaded.read()
    st.info(f"Uploaded: {uploaded.name} — {len(raw):,} bytes")
    with st.spinner("Extracting text..."):
        text = extract_text_from_bytes(uploaded.name, raw)
    if not text.strip():
        st.error("No extractable text found. For images use OCR by installing pytesseract and system tesseract.")
    else:
        st.success(f"Extracted {len(text):,} characters of text.")
        st.markdown("### Preview")
        st.write(text[:2000] + ("..." if len(text) > 2000 else ""))
        chunks = chunk_text(text, max_chars=max_chunk_chars)

        # Optionally load models now
        summarizer = None
        qa = None
        embedder = None
        if run_load_models:
            with st.spinner("Loading summarizer, QA and embedder..."):
                summarizer = load_summarizer()
                qa = load_qa()
                embedder = load_embedder()
            st.success("Models loaded (if available).")

        st.markdown("---")
        tabs = st.tabs(["Summary", "Keywords", "Semantic Search", "QA", "Pages/Chunks"])

        with tabs[0]:
            st.header("Automatic Summary")
            if st.button("Generate summary"):
                with st.spinner("Summarizing..."):
                    if summarizer is None:
                        summarizer = load_summarizer()
                    if summarizer is None:
                        st.error("Summarizer not available. Install 'transformers' and compatible runtime.")
                    else:
                        try:
                            if len(text) < 2000:
                                s = summarizer(text, max_length=200, min_length=40, do_sample=False)[0]['summary_text']
                            else:
                                # summarize per chunk, then combine
                                sub = []
                                for ch in chunks:
                                    try:
                                        sub.append(summarizer(ch, max_length=150, min_length=30, do_sample=False)[0]['summary_text'])
                                    except Exception:
                                        sub.append(ch[:300])
                                joined = " ".join(sub)
                                try:
                                    s = summarizer(joined, max_length=300, min_length=60, do_sample=False)[0]['summary_text']
                                except Exception:
                                    s = joined[:1000]
                            st.write(s)
                            st.download_button("Download summary", data=s, file_name="summary.txt")
                        except Exception as e:
                            st.error(f"Summarization failed: {e}")

        with tabs[1]:
            st.header("Keywords & Key Sentences")
            if st.button("Extract keywords"):
                kws = extract_keywords_yake(text, max_keywords=30)
                if kws:
                    st.write("Top keywords (keyword — score):")
                    for kw, sc in kws:
                        st.write(f"- {kw} — {sc:.4f}")
                else:
                    st.write("YAKE not available or failed to extract keywords.")
            st.write("### Heuristic key sentences")
            kw_list = [k for k, _ in extract_keywords_yake(text, max_keywords=10)]
            sentences = re.split(r'(?<=[\.\!\?])\s+', text)
            shown = 0
            for sent in sentences:
                if shown >= 10:
                    break
                for kw in kw_list:
                    if re.search(r"\b" + re.escape(kw) + r"\b", sent, flags=re.I):
                        st.write(f"- {sent}")
                        shown += 1
                        break

        with tabs[2]:
            st.header("Semantic Search")
            q = st.text_input("Enter a query to search the document (semantic)")
            if st.button("Search") or q:
                with st.spinner("Running semantic search..."):
                    if embedder is None:
                        embedder = load_embedder()
                    if embedder is None:
                        st.error("Embedding model not available. Install 'sentence-transformers'.")
                    else:
                        emb = embed_texts(embedder, chunks)
                        res = semantic_search(q, chunks, emb, embedder, top_k=top_k)
                        if res:
                            for rank, (i, score, passage) in enumerate(res, start=1):
                                st.write(f"### Result {rank} — score {score:.3f}")
                                st.write(passage[:1000] + ("..." if len(passage) > 1000 else ""))
                        else:
                            st.write("No results.")

        with tabs[3]:
            st.header("Question Answering (QA)")
            user_q = st.text_input("Ask a question about the file")
            if st.button("Answer") and user_q:
                with st.spinner("Answering..."):
                    if qa is None:
                        qa = load_qa()
                    if embedder is None:
                        embedder = load_embedder()
                    if qa is None or embedder is None:
                        st.error("QA or embeddings not available. Install 'transformers' and 'sentence-transformers'.")
                    else:
                        emb = embed_texts(embedder, chunks)
                        res = semantic_search(user_q, chunks, emb, embedder, top_k=top_k)
                        context = "\n\n".join([r[2] for r in res])
                        try:
                            answer = qa(question=user_q, context=context)
                            st.write("**Answer:**")
                            st.write(answer.get("answer", ""))
                            st.write(f"_Score: {answer.get('score', 0):.3f}_")
                        except Exception as e:
                            st.error(f"QA failed: {e}")

        with tabs[4]:
            st.header("Pages / Chunks")
            st.write(f"Document split into {len(chunks)} chunk(s) with max {max_chunk_chars} chars each.")
            idx = st.number_input("Chunk number (1-based)", min_value=1, max_value=max(1, len(chunks)), value=1)
            st.write(chunks[idx-1] if chunks else "No chunks available.")
else:
    st.info("Upload a file to get started. Images need pytesseract + tesseract (system) for OCR.")

st.markdown("---")
st.write("Notes: For best results install optional libraries: `pip install PyPDF2 python-docx python-pptx pillow pytesseract beautifulsoup4 yake sentence-transformers transformers torch`.")
st.write("OCR requires system Tesseract: https://github.com/tesseract-ocr/tesseract (install separately).")
