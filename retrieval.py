# retrieval.py
import os, json
from collections import defaultdict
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

def search_unique_by_source(
    index,
    mapping,
    model,
    texts,
    query: str,
    k_sources: int = 3,
    chunks_per_source: int = 1,
    fanout: int | None = None,
) -> Tuple[List[str], List[str]]:
    """
    Return up to (k_sources * chunks_per_source) chunks, preferring unique sources first.
    """
    if fanout is None:
        # ask for more candidates than you need so you can find diverse sources
        fanout = max(50, k_sources * chunks_per_source * 10)

    q_emb = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    scores, ids = index.search(q_emb, fanout)

    selected_idxs: List[int] = []
    per_source_count = defaultdict(int)
    chosen_sources_in_order: List[str] = []

    for i in ids[0]:
        meta = mapping[int(i)]
        src = meta.get("source", "")
        norm_src = src.lower()

        # If we still need new sources, only take the first chunk from unseen sources
        if norm_src not in per_source_count and len(chosen_sources_in_order) < k_sources:
            per_source_count[norm_src] = 0
            chosen_sources_in_order.append(norm_src)

        # Add chunk if this source is either newly chosen or still under its per-source cap
        if norm_src in per_source_count and per_source_count[norm_src] < chunks_per_source:
            selected_idxs.append(int(i))
            per_source_count[norm_src] += 1

        # Stop when we have enough across all chosen sources
        total_needed = k_sources * chunks_per_source
        if len(selected_idxs) >= total_needed:
            break

    # If not enough unique sources were found, backfill from the remaining candidates regardless of source
    if len(selected_idxs) < k_sources * chunks_per_source:
        for i in ids[0]:
            ii = int(i)
            if ii not in selected_idxs:
                selected_idxs.append(ii)
                if len(selected_idxs) >= k_sources * chunks_per_source:
                    break

    # Build context texts + citations (dedup citations)
    ctx_blocks, cites = [], []
    for ii in selected_idxs:
        meta = mapping[ii]
        cite = meta.get("source", "")
        if "sheet" in meta:
            cite = f"{cite} (sheet: {meta['sheet']})"
        cites.append(cite)
        ctx_blocks.append(_trim(texts[ii]))
    unique_cites = list(dict.fromkeys(cites))
    return ctx_blocks, unique_cites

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