# retrieval.py
import os, json
from typing import List, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from indexer import INDEX_FNAME, MAP_FNAME, META_FNAME, TEXTS_FNAME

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
    with open(os.path.join(index_dir, TEXTS_FNAME), "r", encoding="utf-8") as f:
        texts = json.load(f)

    model = SentenceTransformer(embed_model_name)
    return index, mapping, model, texts

def _trim(t: str, max_chars: int = 800) -> str:
    t = (t or "").strip()
    return t[:max_chars]

def search(index, mapping, model, texts, query: str, top_k: int = 5) -> Tuple[List[str], List[str]]:
    q_emb = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    scores, ids = index.search(q_emb, top_k)
    ctx_blocks, cites = [], []
    for i in ids[0]:
        meta = mapping[int(i)]
        cite = meta.get("source", "")
        if "sheet" in meta:
            cite = f"{cite} (sheet: {meta['sheet']})"
        cites.append(cite)
        ctx_blocks.append(_trim(texts[int(i)]))

    # De-duplicate citations (preserve order)
    unique_cites = list(dict.fromkeys(cites))
    return ctx_blocks, unique_cites
