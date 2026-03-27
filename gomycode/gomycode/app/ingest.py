import os
import json
import faiss
import numpy as np
import fitz  # PyMuPDF
import requests
from typing import List, Tuple

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
STORE_DIR = os.path.join(DATA_DIR, "storage")
INDEX_PATH = os.path.join(STORE_DIR, "index.faiss")
META_PATH = os.path.join(STORE_DIR, "meta.jsonl")

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

def read_pdf_text(path: str) -> str:
    """Extract text from PDF file."""
    print(f"Reading PDF: {os.path.basename(path)}")
    doc = fitz.open(path)
    texts = []
    for page_num, page in enumerate(doc, 1):
        t = page.get_text("text")
        if t.strip():  # Only add non-empty pages
            texts.append(t)
        else:
            print(f"  Warning: Page {page_num} appears to be empty")
    doc.close()
    
    if not texts:
        print(f"  Warning: No text extracted from {path}")
        return ""
    
    print(f"  Extracted text from {len(texts)} pages")
    return "\n".join(texts)

def clean_text(t: str) -> str:
    """Clean and normalize text."""
    return " ".join(t.split())

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Split text into overlapping chunks."""
    if not text.strip():
        return []
    
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += (chunk_size - overlap)
        if i >= len(words):
            break
    return chunks

def embed_texts(texts: List[str]) -> np.ndarray:
    """Generate embeddings for text chunks."""
    if not texts:
        return np.array([]).reshape(0, 384)  # Default dimension for most models
    
    print(f"Generating embeddings for {len(texts)} chunks...")
    
    BACKEND = os.environ.get("EMBED_BACKEND", "ollama").lower()
    if BACKEND == "st":
        from sentence_transformers import SentenceTransformer
        st_model = os.environ.get("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        enc = SentenceTransformer(st_model)
        mat = enc.encode(texts, batch_size=32, show_progress_bar=True, convert_to_numpy=True).astype("float32")
        # normalize rows
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    # default: ollama embeddings
    vecs = []
    for i, t in enumerate(texts):
        if i % 50 == 0:  # Progress indicator
            print(f"  Processing chunk {i+1}/{len(texts)}")
        
        payload = {"model": EMBEDDING_MODEL, "prompt": t}
        try:
            r = requests.post(f"{OLLAMA_URL}/api/embeddings", json=payload, timeout=120)
            if r.status_code == 404:
                raise RuntimeError(
                    "Ollama /api/embeddings not found. Set EMBED_BACKEND=st to use Sentence-Transformers, "
                    "or upgrade Ollama and pull 'nomic-embed-text'."
                )
            r.raise_for_status()
            v = np.array(r.json()["embedding"], dtype="float32")
            v /= max(np.linalg.norm(v), 1e-12)
            vecs.append(v)
        except requests.exceptions.RequestException as e:
            print(f"  Error processing chunk {i}: {e}")
            raise
    
    return np.vstack(vecs)

def build_faiss_index(embeddings: np.ndarray):
    """Build FAISS index from embeddings."""
    if embeddings.size == 0:
        raise ValueError("No embeddings to index")
    
    dim = embeddings.shape[1]
    print(f"Building FAISS index with {embeddings.shape[0]} vectors of dimension {dim}")
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

def ingest_all_pdfs() -> Tuple[int, int]:
    """Ingest all PDFs from the PDF directory."""
    # Ensure directories exist
    os.makedirs(STORE_DIR, exist_ok=True)
    
    # Check if PDF directory exists
    if not os.path.exists(PDF_DIR):
        raise RuntimeError(f"PDF directory not found: {PDF_DIR}")
    
    # Find all PDF files
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        raise RuntimeError(f"No PDFs found in {PDF_DIR}")
    
    print(f"Found {len(pdf_files)} PDF files:")
    for pdf in pdf_files:
        print(f"  - {pdf}")
    
    meta_out = open(META_PATH, "w", encoding="utf-8")
    all_chunks = []
    metadatas = []

    for pdf_name in pdf_files:
        path = os.path.join(PDF_DIR, pdf_name)
        
        # Check if file is accessible
        if not os.path.isfile(path):
            print(f"Skipping {pdf_name}: file not accessible")
            continue
            
        try:
            raw = read_pdf_text(path)
            if not raw.strip():
                print(f"Skipping {pdf_name}: no text content found")
                continue
                
            text = clean_text(raw)
            chunks = chunk_text(text, chunk_size=900, overlap=150)
            
            if not chunks:
                print(f"Skipping {pdf_name}: no chunks generated")
                continue
                
            print(f"Generated {len(chunks)} chunks from {pdf_name}")
            
            for idx, ch in enumerate(chunks):
                metadatas.append({
                    "source": pdf_name, 
                    "chunk_id": idx, 
                    "text": ch,
                    "chunk_length": len(ch)
                })
                all_chunks.append(ch)
                
        except Exception as e:
            print(f"Error processing {pdf_name}: {e}")
            continue

    if not all_chunks:
        raise RuntimeError("No chunks generated from any PDF files")

    print(f"\nTotal chunks to embed: {len(all_chunks)}")
    
    # Generate embeddings
    emb = embed_texts(all_chunks)
    
    # Build and save index
    index = build_faiss_index(emb)
    faiss.write_index(index, INDEX_PATH)
    print(f"FAISS index saved to: {INDEX_PATH}")

    # Save metadata
    for m in metadatas:
        meta_out.write(json.dumps(m, ensure_ascii=False) + "\n")
    meta_out.close()
    print(f"Metadata saved to: {META_PATH}")

    return len([f for f in pdf_files if any(m["source"] == f for m in metadatas)]), len(all_chunks)

if __name__ == "__main__":
    try:
        n_pdfs, n_chunks = ingest_all_pdfs()
        print(f"\n✅ Successfully ingested {n_pdfs} PDFs -> {n_chunks} chunks")
        print(f"Index saved to: {INDEX_PATH}")
        print(f"Metadata saved to: {META_PATH}")
    except Exception as e:
        print(f"❌ Error during ingestion: {e}")
        exit(1)