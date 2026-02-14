from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from rag import answer

app = FastAPI(title="Mysoft Heaven (BD) Ltd. RAG Chatbot")
templates = Jinja2Templates(directory="templates")

# Simple in-memory session store (demo). For production, use Redis/db.
SESSIONS = {}

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/chat")
async def chat(payload: dict):
    session_id = payload.get("session_id", "default")
    query = (payload.get("message") or "").strip()

    if not query:
        return JSONResponse({"answer": "মেসেজ খালি। অনুগ্রহ করে প্রশ্ন লিখুন।", "citations": [], "confidence": "low"})

    history = SESSIONS.get(session_id, [])
    res = answer(query, chat_history=history, k=5, threshold=0.42)

    # Save memory (user + assistant)
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": res["answer"]})
    SESSIONS[session_id] = history[-20:]  # cap

    return JSONResponse(res)
