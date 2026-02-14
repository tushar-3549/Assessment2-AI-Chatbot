import os, pickle
import numpy as np
import faiss

from pypdf import PdfReader
from docx import Document as DocxDocument
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

COMPANY_ID = os.getenv("COMPANY_ID", "mysoft")
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-base")

DATA_DIR = f"data/{COMPANY_ID}"
INDEX_DIR = "indexes"
os.makedirs(INDEX_DIR, exist_ok=True)

def read_pdf(path):
    reader = PdfReader(path)
    texts = []
    for i, page in enumerate(reader.pages):
        t = page.extract_text() or ""
        texts.append((t, i+1))
    return texts

def read_docx(path):
    doc = DocxDocument(path)
    full = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    return [(full, None)]

def read_txt(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [(f.read(), None)]

def recursive_chunk(text, chunk_size=1000, overlap=180):
    text = (text or "").replace("\r", "\n")
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    cur = ""
    for p in paragraphs:
        if len(cur) + len(p) + 2 <= chunk_size:
            cur = (cur + "\n\n" + p).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)

    final = []
    for i, c in enumerate(chunks):
        if i == 0:
            final.append(c)
        else:
            prev = final[-1]
            tail = prev[-overlap:] if len(prev) > overlap else prev
            final.append((tail + "\n" + c).strip())
    return final

def load_documents():
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"Data folder not found: {DATA_DIR}")

    docs = []
    for fn in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, fn)
        if not os.path.isfile(path):
            continue
        if fn.lower().endswith(".pdf"):
            for (txt, page) in read_pdf(path):
                docs.append({"text": txt, "source": fn, "page": page})
        elif fn.lower().endswith(".docx"):
            for (txt, page) in read_docx(path):
                docs.append({"text": txt, "source": fn, "page": page})
        elif fn.lower().endswith(".txt"):
            for (txt, page) in read_txt(path):
                docs.append({"text": txt, "source": fn, "page": page})
    return docs

def main():
    raw_docs = load_documents()
    if not raw_docs:
        print(f"No documents found in {DATA_DIR}. Add PDFs/DOCX/TXT and re-run.")
        return

    model = SentenceTransformer(EMBED_MODEL)

    chunks = []
    metadatas = []

    for d in raw_docs:
        text = d["text"]
        if not (text or "").strip():
            continue
        for idx, ch in enumerate(recursive_chunk(text)):
            if not ch.strip():
                continue
            metadatas.append({
                "company_id": COMPANY_ID,
                "source": d["source"],
                "page": d["page"],
                "chunk_id": f"{d['source']}::p{d['page']}::c{idx}"
            })
            chunks.append(ch)

    if not chunks:
        print("No text could be extracted/chunked from the provided documents.")
        return

    def format_passage(x): 
        return "passage: " + x

    embs = model.encode([format_passage(c) for c in chunks], normalize_embeddings=True)
    embs = np.array(embs, dtype="float32")

    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity when embeddings normalized
    index.add(embs)

    faiss.write_index(index, f"{INDEX_DIR}/{COMPANY_ID}.faiss")
    with open(f"{INDEX_DIR}/{COMPANY_ID}_store.pkl", "wb") as f:
        pickle.dump({"chunks": chunks, "metadatas": metadatas}, f)

    print(f"Done  chunks={len(chunks)}  index_saved={INDEX_DIR}/{COMPANY_ID}.faiss")

if __name__ == "__main__":
    main()
