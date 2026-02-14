# Mysoft Heaven (BD) Ltd.–Specific AI Chatbot (RAG) with Web Interface

## Objective

Build a web-based AI chatbot that answers questions **strictly** from Mysoft Heaven (BD) Ltd.–provided documents (e.g., company overview, services, products, certifications, platforms, project descriptions).  
The chatbot must **not** use external knowledge and must safely reject unsupported questions.

---

## Key Features

- **Retrieval-Augmented Generation (RAG)** pipeline
- **Vector database:** FAISS (local, fast, simple)
- **Web UI:** HTML + FastAPI
- **Strict grounding:** Answers are generated only from retrieved document context
- **Safety:** Out-of-scope queries are rejected with a fallback message
- **Bonus:** Conversation memory (session-based) + confidence labeling

---

## Installation

### 1) Create & activate a virtual environment

**Linux/Mac**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies
   `pip install -r requirements.txt`

## How to run:

_Step 1 — Add documents_

Put company documents into:

data/mysoft/

- pdf, .docx supported

_Step 2 — Build the vector index (FAISS)_
`python3 ingest.py`

_Step 3 — Start the server_
`uvicorn app:app --reload --host 0.0.0.0 --port 8000`

## Must Explain

1. Document Chunking Strategy

Where: ingest.py -> recursive_chunk(text, chunk_size=1000, overlap=180)

Approach:

Text is split by paragraphs (\n\n) and combined until it reaches chunk_size (default: 1000 chars).

Overlap (overlap=180) is added by prefixing each new chunk with the tail of the previous chunk.

Why chunking matters:

Large documents cannot be embedded effectively as a single vector.

Chunking improves retrieval precision and helps the chatbot cite the most relevant sections.

2. Embedding Model Choice

Model: intfloat/multilingual-e5-base (Sentence-Transformers)

Why this model:

It is a strong general-purpose embedding model.

It supports multilingual text (important if documents contain Bangla + English).

Works well with cosine similarity when embeddings are normalized.

Important formatting for E5 models:

Document embeddings use prefix: passage: ...

Query embeddings use prefix: query: ...

This is implemented in:

ingest.py: format_passage(x) -> "passage: " + x

rag.py: \_format_query(q) -> "query: " + q

3. Handling Irrelevant / Unsupported Queries

The chatbot is designed to be strictly grounded:

Retrieval threshold:

After FAISS retrieval, the top similarity score is checked.

If top_score < threshold (default: 0.42), the chatbot returns a safe fallback message:

“I cannot find reliable support in the provided company documents…”

Strict system policy (prompt rule):

The LLM is instructed to answer ONLY from the provided CONTEXT.

If the answer is not explicitly in context, it must say it does not have that information.

Result:

Out-of-scope questions (e.g., politics, general knowledge) are rejected instead of hallucinated.

4. Multi-Company Support (Future Architecture)

This project is already structured for multiple companies using COMPANY_ID.

How it works:

Documents stored per company:

data/<COMPANY_ID>/

Separate indexes per company:

indexes/<COMPANY_ID>.faiss
indexes/<COMPANY_ID>\_store.pkl

To add a new company:

Set COMPANY_ID=new_company in .env

Add documents to data/new_company/

Run python3 ingest.py

Start the server

This isolates data and prevents cross-company leakage.

**OUTPUT (SCREENSHOT)**

![alt text](output_ui.png)
