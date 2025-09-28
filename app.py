# app.py
import os
import time
import json
import pandas as pd
import streamlit as st

from models import EMBEDDING_CHOICES, TermJSON
from io_utils import read_input_excel, export_results_xlsx
from indexer import Indexer
from retrieval import load_index, search, search_unique_by_source
from llm import build_prompt, generate_json
import requests

DOCS_DIR = "data/docs"
INDEX_DIR = "data/index"

# NEW: dynamic application folders
DOCS_ROOT = "data/docs"
INDEX_ROOT = "data/index"

#=====================================

#=====================================

def list_applications(root: str = DOCS_ROOT) -> list[str]:
    """List immediate subfolders under DOCS_ROOT as 'applications'."""
    if not os.path.exists(root):
        os.makedirs(root, exist_ok=True)
    apps = []
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if os.path.isdir(p):
            apps.append(name)
    return apps

def app_paths(app_name: str) -> tuple[str, str]:
    """Return (docs_dir, index_dir) for an app."""
    docs_dir = os.path.join(DOCS_ROOT, app_name)
    index_dir = os.path.join(INDEX_ROOT, app_name)
    os.makedirs(docs_dir, exist_ok=True)
    os.makedirs(index_dir, exist_ok=True)
    return docs_dir, index_dir

def read_index_meta(index_dir: str) -> dict | None:
    """Peek at meta.json if present to show chunk count, etc."""
    meta_path = os.path.join(index_dir, "meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

#-------------------
st.set_page_config(page_title="Column Definer (Local RAG)", layout="wide")
st.title("Enterprise Glossary Assistant (Local RAG)")
#-------------------
# --- Sidebar ---
st.sidebar.header("⚙️ Configuration")


# --- New: Application selection ---
apps = list_applications()
if not apps:
    st.sidebar.warning(
        "No application folders found in `data/docs`.\n\n"
        "Create one (e.g., `data/docs/Siebel`) and place your documents inside."
    )
selected_app = st.sidebar.selectbox("Application", apps or ["(no apps found)"], index=0, disabled=not apps)

# Compute per-app paths
DOCS_DIR, INDEX_DIR = app_paths(selected_app) if apps else (DOCS_ROOT, INDEX_ROOT)

# Optional: unique-by-source toggles if you added them
prefer_unique = st.sidebar.checkbox("Prefer unique sources", value=True)
unique_sources = st.sidebar.number_input("Unique sources to include", 1, 10, 3)
chunks_per_source = st.sidebar.number_input("Chunks per source", 1, 3, 1)


#-------------------
def list_ollama_models() -> list[str]:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        r.raise_for_status()
        data = r.json()
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []

#---------------------

embed_model = st.sidebar.selectbox("Embedding Model", EMBEDDING_CHOICES, index=0)
#gen_model = st.sidebar.selectbox("Generator LLM (Ollama)", index=0)
available_models = list_ollama_models()
default_fallback = ["gemma3:4b", "qwen2.5:7b-instruct", "llama3:8b", "mistral:7b-instruct"]
choices = available_models or default_fallback
gen_model = st.sidebar.selectbox("Generator LLM (Ollama)", choices, index=0)
temperature = st.sidebar.slider("LLM Temperature", 0.0, 0.4, 0.1)
top_k = st.sidebar.slider("Top-K retrieved", 1, 5, 3)

build_btn = st.sidebar.button("🔧 Build/Reload Index")
clear_btn = st.sidebar.button("🧹 Clear Index")

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Docs folder**: `{DOCS_DIR}`")
st.sidebar.markdown(f"**Index folder**: `{INDEX_DIR}`")

# session state
if "index_ready" not in st.session_state:
    st.session_state.index_ready = False
if "results_df" not in st.session_state:
    st.session_state.results_df = None

# Build / Clear index actions
if build_btn:
    with st.spinner(f"Building index for **{selected_app}**..."):
        idx = Indexer(DOCS_DIR, INDEX_DIR, embed_model)
        info = idx.build()
        st.session_state.index_ready = True
    st.success(f"[{selected_app}] Index built: {info['num_chunks']} chunks (elapsed {info['elapsed_sec']}s).")

if apps and clear_btn:
    idx = Indexer(DOCS_DIR, INDEX_DIR, embed_model)
    idx.clear()
    st.session_state.index_ready = False
    st.success(f"[{selected_app}] Index cleared.")

# Check index status per app
if apps:
    idx = Indexer(DOCS_DIR, INDEX_DIR, embed_model)
    ready = idx.is_ready()
    st.session_state.index_ready = ready
    meta = read_index_meta(INDEX_DIR)
    if ready:
        chunks = meta.get("num_chunks") if meta else "?"
        st.info(f"[{selected_app}] Index ready ✅ — chunks: {chunks}")
    else:
        st.warning(f"[{selected_app}] Index not found ❌. Build it from the sidebar.")
else:
    st.warning("Set up at least one application folder in `data/docs/<AppName>`.")


# --- Upload + run UI (unchanged except load_index uses per-app INDEX_DIR) ---

st.markdown("### 1) Upload Column List (Excel)")
upl = st.file_uploader("Choose an Excel (.xlsx) with columns: SCHEMA, TABLE_NAME, COLUMN_NAME", type=["xlsx"])

run_col1, run_col2 = st.columns([1,1])
with run_col1:
    run_btn = st.button("▶️ Generate Definitions", type="primary", disabled=not (upl and st.session_state.index_ready))
with run_col2:
    export_btn = st.button("💾 Export to Excel", disabled=st.session_state.results_df is None)

if upl:
    with st.spinner("Validating input..."):
        tmp_path = os.path.join("data", f"uploaded_{int(time.time())}.xlsx")
        os.makedirs("data", exist_ok=True)
        with open(tmp_path, "wb") as f:
            f.write(upl.read())
        try:
            input_df = read_input_excel(tmp_path)
            st.success(f"Loaded {len(input_df)} rows.")
            st.dataframe(input_df, use_container_width=True)
        except Exception as e:
            st.error(str(e))
            input_df = None
else:
    input_df = None

if run_btn and input_df is not None:
    st.markdown(f"### 2) Generating for **{selected_app}**…")
    try:
        # If you implemented unique-by-source, import it; otherwise fall back
        
        index, mapping, enc_model, texts = load_index(INDEX_DIR, embed_model)

        # Optional one-time warmup
        try:
            _ = generate_json(gen_model, 0.2, [
                {"role":"system","content":"Return JSON only."},
                {"role":"user","content":'{"ping": true}'}
            ])
        except Exception:
            pass

        rows = []
        prog = st.progress(0.0)
        for idx_row, row in input_df.iterrows():
            q = f"{row['SCHEMA']} {row['TABLE_NAME']} {row['COLUMN_NAME']} column definition for data catalog"
            if prefer_unique:
                chunks, cites = search_unique_by_source(
                    index, mapping, enc_model, texts, q,
                    k_sources=int(unique_sources),
                    chunks_per_source=int(chunks_per_source),
                )
            else:
                # simple fallback search (if still present)
                
                chunks, cites = search(index, mapping, enc_model, texts, q, top_k=top_k)

            msgs = build_prompt(row.to_dict(), chunks, cites)
            try:
                tj: TermJSON = generate_json(gen_model, temperature, msgs)
            except Exception as e:
            # graceful fallback
                tj = TermJSON(
                    term=row["COLUMN_NAME"],
                    definition="Draft definition synthesized from retrieved citations. Please review.",
                    synonyms=[],
                    sources=cites[:3],
                    confidence=0.4
                )
            unique_cites = list(dict.fromkeys(cites))
            rows.append({
                "Application (Selected)": selected_app,
                "SCHEMA": row["SCHEMA"],
                "TABLE_NAME": row["TABLE_NAME"],
                "COLUMN_NAME": row["COLUMN_NAME"],
                "Definition": tj.definition,
                "Synonyms": "; ".join(tj.synonyms),
                "Confidence": tj.confidence,
                "Citations": "\n".join(unique_cites[:5])

            })
            prog.progress((idx_row + 1) / len(input_df))

        st.session_state.results_df = pd.DataFrame(rows)
        st.success(f"Generation complete for [{selected_app}].")
        st.markdown("### 3) Review & Edit")
        st.session_state.results_df = st.data_editor(
            st.session_state.results_df, use_container_width=True, num_rows="fixed"
        )
    except RuntimeError as e:
        # this hits if index was built with a different embedding model
        st.error(str(e))
        st.info("Tip: Rebuild the index for this application with the selected embedding model.")
        
if export_btn and st.session_state.results_df is not None:
        out_path = os.path.join("data", f"column_definitions_{int(time.time())}.xlsx")
        export_results_xlsx(st.session_state.results_df, out_path)
        st.success(f"Exported to {out_path}")
        with open(out_path, "rb") as f:
            #st.download_button("⬇️ Download Excel", f, file_name=os.path.basename(out_path), mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            st.download_button(
                "⬇️ Download Excel",
                data=f,
                file_name=os.path.basename(out_path),
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )