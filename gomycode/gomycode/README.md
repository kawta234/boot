# GoMyCode Brochures RAG Agent (FAISS + Ollama Llama 3.1)

A minimal, single-agent RAG system that ingests 5 GoMyCode brochures (PDFs), builds a FAISS vector database
with local embeddings, and serves a conversational lead-qualification chatbot that encourages booking a center visit.

> **Stack:** PyMuPDF (PDF text only), FAISS, Ollama (Llama 3.1 for chat, `nomic-embed-text` for embeddings), FastAPI, vanilla HTML/JS.

---

## 1) Quickstart

### Prereqs
- Python 3.10+
- Ollama running locally
- Models (first run will auto-pull):
  - Chat: `llama3.1` (the "latest" tag will resolve to your installed latest patch)
  - Embeddings: `nomic-embed-text`

### Install
```bash

python -m venv .venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Add the brochures
Place your 5 GoMyCode brochures PDF files into `data/pdfs/` (no OCR is used; pure text extraction via PyMuPDF).

### Start the server
```bash
# Terminal 1: ensure Ollama is running
ollama serve

# Terminal 2: run the API + web
uvicorn app.server:app --reload --port 8000
```
Open http://localhost:8000 in your browser.

---

## 2) What this does

1. **Ingest & Preprocess** (`/ingest`):
   - Loads all PDFs in `data/pdfs/`.
   - Extracts text with **PyMuPDF** (no Tesseract required).
   - Cleans and splits into **overlap chunks**.
   - Generates embeddings using **Ollama embeddings API** with `nomic-embed-text`.
   - Builds a **FAISS** index and saves:
     - `data/storage/index.faiss`
     - `data/storage/meta.jsonl` (chunk metadata)

2. **RAG Chat Agent** (`/chat`):
   - Retrieves top-k chunks from FAISS for the user query.
   - Sends a single, structured prompt to **Llama 3.1** through Ollama **/api/chat**.
   - The agent is designed to:
     - Answer questions about the training programs (from brochures).
     - **Qualify the lead** (name, background, interests, goals, readiness).
     - **Drive a visit booking** at the training center as the final step before payment.

3. **Web UI**:
   - Simple chat box to test the agent.
   - Upload endpoint to add more PDFs on the fly (optional).

---

## 3) Agent design (lead qualification)

The system prompt instructs the agent to:
- Greet and clarify context: prospective student for GoMyCode.
- Extract (politely, conversationally) the following:
  - Full name
  - Background (education/work)
  - Interests (tracks/skills)
  - Goals (career/job/outcome timeline)
  - Readiness (budget, when to start, city)
- Always answer program questions precisely using retrieved brochure snippets.
- After answering, gently **invite to book a center visit** and provide a clear next step.

We maintain state in the front-end (minimal) and prompt the LLM to summarize collected lead fields if missing.

---

## 4) Limitations & next steps

- **No OCR**: If brochures contain scanned images, text may be missing. Next step: add OCR layer if needed.
- **Basic retrieval**: Uses cosine similarity on normalized embeddings; could be improved with re-ranking.
- **No persistence for chat history** beyond the session: upgrade to a DB if needed.
- **Security**: This is a demo. Add auth/rate limiting for production.
- **Evaluation**: Add retrieval QA tests & small gold set to validate answers.

---

## 5) Endpoints

- `POST /ingest` — (re)builds FAISS from PDFs found in `data/pdfs/`.
- `POST /upload` — upload a PDF (form file) to `data/pdfs/`.
- `POST /chat` — body: `{ "message": "..." }`

---

## 6) Testing instructions

1. Put 5 PDFs in `data/pdfs/`.
2. Call `POST /ingest` (or click the **Ingest PDFs** button in the UI).
3. Ask questions like:
   - “What are the prerequisites for the Full-Stack program?”
   - “How long is the Data Science track and what does the syllabus include?”
4. The agent will also ask for your details to qualify your lead and finally suggest booking a visit.

Enjoy!


---

## Bundling PDFs inside the project

To ship the PDFs **inside the codebase**, just place/copy your 5 brochures into `data/pdfs/` *before* you run the server
and commit them to your repo. On server start, if no FAISS index exists, it will automatically build the index from whatever
is present in `data/pdfs/` (or set `FORCE_REBUILD=1` to rebuild).

```
export FORCE_REBUILD=1   # Windows (Powershell): $env:FORCE_REBUILD='1'
uvicorn app.server:app --reload --port 8000
```
