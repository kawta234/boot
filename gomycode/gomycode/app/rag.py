import os, json
import faiss
import numpy as np
from typing import List

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
STORE_DIR = os.path.join(DATA_DIR, "storage")
INDEX_PATH = os.path.join(STORE_DIR, "index.faiss")
META_PATH = os.path.join(STORE_DIR, "meta.jsonl")

def load_index_and_meta():
    if not os.path.exists(INDEX_PATH):
        raise RuntimeError("Vector index not found. Run ingestion first.")
    index = faiss.read_index(INDEX_PATH)
    meta = []
    with open(META_PATH, "r", encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line))
    return index, meta

def search(index, query_vec: np.ndarray, top_k: int = 6):
    D, I = index.search(query_vec[None, :], top_k)
    return I[0].tolist()

def load_query_embedding(vec):
    v = np.array(vec, dtype="float32")
    v /= max(np.linalg.norm(v), 1e-12)
    return v

def build_context(snippets, max_chars: int = 2400) -> str:
    out = []
    total = 0
    for s in snippets:
        txt = s["text"]
        piece = f"[Source: {s['source']} | Chunk {s['chunk_id']}]\n{txt}\n---\n"
        if total + len(piece) > max_chars:
            break
        out.append(piece)
        total += len(piece)
    return "\n".join(out)
