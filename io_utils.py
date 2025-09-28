# io_utils.py
import os
import re
import pandas as pd
from typing import List, Dict, Any
from PyPDF2 import PdfReader
from docx import Document

REQ_COLS = ["SCHEMA", "TABLE_NAME", "COLUMN_NAME"]

def read_input_excel(xlsx_path: str) -> pd.DataFrame:
    """Read input Excel and validate required columns."""
    df = pd.read_excel(xlsx_path)
    missing = [c for c in REQ_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Found: {list(df.columns)}")
    return df[REQ_COLS].fillna("")

def export_results_xlsx(df: pd.DataFrame, out_path: str) -> str:
    """Export results dataframe to Excel."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_excel(out_path, index=False)
    return out_path

def load_text_from_file(path: str) -> Any:
    """Load text from supported doc types. Returns str or dict(sheet->DataFrame) for Excel."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".md"):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if ext == ".pdf":
        txt = []
        reader = PdfReader(path)
        for page in reader.pages:
            try:
                txt.append(page.extract_text() or "")
            except Exception:
                pass
        return "\n".join(txt)
    if ext == ".docx":
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    if ext == ".csv":
        try:
            return pd.read_csv(path).to_string(index=False)
        except Exception:
            return ""
    if ext in (".xlsx", ".xls"):
        try:
            return pd.read_excel(path, sheet_name=None)  # dict of sheet -> DataFrame
        except Exception:
            return ""
    return ""

def split_into_chunks(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Simple text chunker for indexing."""
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks
#----------------------------------

def normalize_synonyms_field(value) -> List[str]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        parts = [p.strip() for p in re.split(r"[;,\n]", value) if p.strip()]
        return parts
    return []

def safe_float(x, default=0.0) -> float:
    try:
        v = float(x)
        return max(0.0, min(1.0, v))
    except Exception:
        return default
