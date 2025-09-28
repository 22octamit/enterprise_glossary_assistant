# indexer.py
import os
import json
import time
from typing import List, Dict, Any
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from io_utils import load_text_from_file, split_into_chunks

META_FNAME = "meta.json"
INDEX_FNAME = "index.faiss"
EMB_FNAME = "embeddings.npy"
MAP_FNAME = "mapping.json"
TEXTS_FNAME = "texts.json"

class Indexer:
    def __init__(self, docs_dir: str, index_dir: str, embed_model_name: str):
        self.docs_dir = docs_dir
        self.index_dir = index_dir
        self.embed_model_name = embed_model_name
        os.makedirs(self.index_dir, exist_ok=True)
        self.model = SentenceTransformer(embed_model_name)

    def _doc_paths(self) -> List[str]:
        paths = []
        for root, _, files in os.walk(self.docs_dir):
            for f in files:
                if f.lower().endswith((".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx", ".xls")):
                    paths.append(os.path.join(root, f))
        return sorted(paths)

    def build(self, chunk_size: int = 900, overlap: int = 150) -> Dict[str, Any]:
        t0 = time.time()
        texts, metas = [], []
        for path in self._doc_paths():
            content = load_text_from_file(path)
            if isinstance(content, dict):  # excel sheets
                for sheet, df in content.items():
                    txt = df.to_string(index=False)
                    for ch in split_into_chunks(txt, chunk_size, overlap):
                        texts.append(ch)
                        metas.append({"source": path, "sheet": sheet})
            else:
                for ch in split_into_chunks(content, chunk_size, overlap):
                    texts.append(ch)
                    metas.append({"source": path})

        if not texts:
            raise RuntimeError("No text extracted from docs. Place files in data/docs.")

        embeddings = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        # persist
        faiss.write_index(index, os.path.join(self.index_dir, INDEX_FNAME))
        np_path = os.path.join(self.index_dir, EMB_FNAME)
        np.save(np_path, embeddings)
        with open(os.path.join(self.index_dir, MAP_FNAME), "w", encoding="utf-8") as f:
            json.dump(metas, f, ensure_ascii=False, indent=2)
        meta = {
            "embedding_model": self.embed_model_name,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "num_chunks": len(texts),
            "built_at": t0,
        }
        with open(os.path.join(self.index_dir, META_FNAME), "w") as f:
            json.dump(meta, f, indent=2)
        with open(os.path.join(self.index_dir, TEXTS_FNAME), "w", encoding="utf-8") as f:
            json.dump(texts, f, ensure_ascii=False)

        return {"num_chunks": len(texts), "dim": dim, "elapsed_sec": round(time.time()-t0, 2)}

    def clear(self):
        for fname in [INDEX_FNAME, EMB_FNAME, MAP_FNAME, META_FNAME, TEXTS_FNAME]:
            fpath = os.path.join(self.index_dir, fname)
            if os.path.exists(fpath):
                os.remove(fpath)

    def is_ready(self) -> bool:
        return all(os.path.exists(os.path.join(self.index_dir, f))
                   for f in [INDEX_FNAME, EMB_FNAME, MAP_FNAME, META_FNAME])
