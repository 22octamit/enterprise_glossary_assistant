# retrieval.py
import os
import json
from typing import List, Tuple, Dict, Any
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from indexer import INDEX_FNAME, MAP_FNAME, META_FNAME

def load_index(index_dir: str, embed_model_name: str):
    meta_path = os.path.join(index_dir, META_FNAME)
    if not os.path.exists(meta_path):
        raise RuntimeError("Index not found. Build the index first.")
    with open(meta_path, "r") as f:
        meta = json.load(f)
    if meta["embedding_model"] != embed_model_name:
        raise RuntimeError(
            f"Index was built with {meta['embedding_model']}, "
            f"but you selected {embed_model_name}. Please rebuild."
        )
    index = faiss.read_index(os.path.join(index_dir, INDEX_FNAME))
    with open(os.path.join(index_dir, MAP_FNAME), "r", encoding="utf-8") as f:
        mapping = json.load(f)
    model = SentenceTransformer(embed_model_name)
    return index, mapping, model

def search(index, mapping, model, query: str, top_k: int = 5) -> Tuple[List[str], List[str]]:
    q_emb = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    scores, ids = index.search(q_emb, top_k)
    chunks, cites = [], []
    for i in ids[0]:
        meta = mapping[int(i)]
        cite = meta.get("source", "")
        if "sheet" in meta:
            cite = f"{cite} (sheet: {meta['sheet']})"
        cites.append(cite)
    # NOTE: we didn't store plain texts to keep footprint low.
    # For generation we pass only citations and ask LLM to use them (retrieval texts are not needed by LLM if you want strict privacy).
    # If you want to pass actual chunk texts to LLM, store texts when building index.
    # For demo quality, we'll recompute the chunk texts by reading sources again (simple/fast for POC).
    # ---- Rehydrate chunks from sources (lightweight) ----
    # To avoid re-parsing the whole file, we just put a stub that indicates the citation.
    # In production, persist chunks to disk.
    chunks = [f"[See source] {c}" for c in cites]
    return chunks, cites
