# llm.py
import json
import requests
from typing import List, Dict
from pydantic import ValidationError
from models import TermJSON

OLLAMA_URL = "http://localhost:11434/api/chat"

SYSTEM_INSTRUCTIONS = """You are an assistant that writes precise, concise data-column definitions.
Return ONLY valid JSON matching this schema:
{
  "term": string,
  "definition": string,
  "synonyms": string[], 
  "sources": string[],
  "confidence": number between 0 and 1
}
Rules:
- Use the provided context & citations.
- If uncertain, give a cautious definition and set confidence between 0.2 and 0.5.
- Keep definition 1-3 sentences. Avoid marketing language.
- Fill synonyms as an array (empty if none).
- Sources should list the citations you were given (do not invent URLs).
"""

def build_prompt(task, context_blocks: List[str], citations: List[str]) -> List[Dict]:
    ctx = "\n".join([f"- CONTEXT {i+1}: {c}" for i, c in enumerate(context_blocks)])
    cites = "\n".join([f"- {c}" for c in citations])

    user = f"""
Task:
Create a definition for this column.

Column:
- SCHEMA: {task['SCHEMA']}
- TABLE_NAME: {task['TABLE_NAME']}
- COLUMN_NAME: {task['COLUMN_NAME']}

Top-K Context (excerpts):
{ctx}

Citations (use as sources):
{cites}

Return ONLY the JSON object.
""".strip()

    return [
        {"role": "system", "content": 'Return ONLY a valid JSON: {"term": str, "definition": str, "synonyms": str[], "sources": str[], "confidence": number 0..1}. Keep definition 1–2 sentences.'},
        {"role": "user", "content": user}
    ]

def generate_json(model_name: str, temperature: float, messages: List[Dict]) -> TermJSON:
    payload = {
    "model": model_name,
    "messages": messages,
    "options": {
        "temperature": float(temperature),
        "num_ctx": 8192,
        "num_predict": 120,
        "format": "json"
    },
    "stream": False
}

    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    content = data.get("message", {}).get("content", "").strip()

    # Try to locate JSON
    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Model did not return JSON. Raw: {content[:200]}...")
    raw_json = content[start:end+1]

    try:
        obj = json.loads(raw_json)
        return TermJSON(**obj)
    except (json.JSONDecodeError, ValidationError):
        # simple fixups
        fix = raw_json.replace("\n", " ")
        fix = fix.replace(",]", "]").replace(",}", "}")
        obj = json.loads(fix)
        return TermJSON(**obj)
