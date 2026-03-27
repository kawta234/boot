import os
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from .ingest import ingest_all_pdfs, PDF_DIR
from .rag import load_index_and_meta, search, load_query_embedding, build_context
from .agent import embed_query, chat_with_llm

app = FastAPI(title="GoMyCode RAG Agent")

# Auto-ingest on startup if no index present or FORCE_REBUILD=1
from .rag import INDEX_PATH
from .ingest import ingest_all_pdfs
@app.on_event("startup")
def _auto_ingest():
    force = os.environ.get("FORCE_REBUILD", "0") == "1"
    if force or not os.path.exists(INDEX_PATH):
        try:
            n_pdfs, n_chunks = ingest_all_pdfs()
            print(f"[startup] Built FAISS index from {n_pdfs} PDFs -> {n_chunks} chunks")
        except Exception as e:
            print(f"[startup] Ingest skipped/failed: {e}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

static_dir = os.path.join(os.path.dirname(__file__), "..", "web")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(static_dir, "index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        return {"ok": False, "error": "Only PDF files are allowed."}
    dest = os.path.join(PDF_DIR, file.filename)
    content = await file.read()
    with open(dest, "wb") as out:
        out.write(content)
    return {"ok": True, "path": dest}

@app.post("/ingest")
def ingest():
    n_pdfs, n_chunks = ingest_all_pdfs()
    return {"ok": True, "pdfs": n_pdfs, "chunks": n_chunks}

@app.post("/chat")
async def chat(message: str = Form(...)):
    q_vec = embed_query(message)
    index, meta = load_index_and_meta()
    import numpy as np
    q = load_query_embedding(q_vec)
    idxs = search(index, q, top_k=6)
    snippets = [meta[i] for i in idxs]
    ctx = build_context(snippets, max_chars=2400)
    answer = chat_with_llm(ctx, message)
    return {"ok": True, "answer": answer, "sources": [{"source": s["source"], "chunk_id": s["chunk_id"]} for s in snippets]}
