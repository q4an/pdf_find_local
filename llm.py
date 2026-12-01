"""Query expansion with a local LLM served by Ollama (http://localhost:11434).

expand_query("ısı denklemi", 8) -> ["heat equation", "diffusion equation", ...]
Results are cached on disk. If Ollama is not running or the model is missing, it returns []
(with a warning on stderr) and search.py simply searches the original query.

Settings (settings.json, all optional):
    "llm_model":  "qwen2.5:3b"                  any model you pulled with `ollama pull`
    "ollama_url": "http://localhost:11434"
"""
import json
import sys

import requests

from common import DATA_DIR, load_settings

DEFAULT_LLM = "qwen2.5:3b"   # ~1.9 GB, fits a 4 GB GPU; Turkish + English
DEFAULT_URL = "http://localhost:11434"
CACHE_PATH = DATA_DIR / "genisletme_onbellek.json"   # query-expansion cache

PROMPT = """You help a researcher search their library of math / science / engineering PDFs (English and Turkish).
Query: "{query}"
Write {n} different search queries that find passages related to this query. Mix these kinds:
1. the exact English technical term (translate it if the query is Turkish),
2. two or three DIFFERENT but closely related concepts, theorems, methods or equations that a textbook
   would discuss near it (not spelling variants of the query),
3. one broader and one narrower technical term.
Format example for the unrelated query "matrix rank" (copy the style, never its words): "rank-nullity theorem", "row reduction", "null space", "linear independence",
"column space", "Gaussian elimination", "dimension of a vector space", "singular value decomposition".
Rules: every item must be about "{query}", not about the example. 2 to 5 words each, no sentences, no explanations, never just rephrase or re-spell the query,
at least {half} of them in English."""

SCHEMA = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
          "required": ["queries"]}


def _load_cache():
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def expand_query(query, n=8, use_cache=True):
    s = load_settings()
    model = s.get("llm_model", DEFAULT_LLM)
    url = s.get("ollama_url", DEFAULT_URL).rstrip("/")
    key = f"{model}|{n}|{query.strip().lower()}"
    cache = _load_cache()
    if use_cache and key in cache:
        return cache[key]
    try:
        r = requests.post(f"{url}/api/chat", timeout=180, json={
            "model": model, "stream": False, "format": SCHEMA, "keep_alive": "5m",
            "options": {"temperature": 0.2, "num_predict": 300},  # cap: a runaway list must not hang the search
            "messages": [{"role": "user", "content": PROMPT.format(query=query, n=n, half=max(1, n // 2))}],
        })
        r.raise_for_status()
        raw = json.loads(r.json()["message"]["content"]).get("queries", [])
    except requests.Timeout:
        print("[expand] LLM took too long (>180 s). Using the plain query.", file=sys.stderr)
        return []
    except requests.ConnectionError:
        print(f"[expand] Ollama is not running at {url} (start it: `ollama serve`). Using the plain query.",
              file=sys.stderr)
        return []
    except (requests.RequestException, ValueError, KeyError) as e:
        print(f"[expand] LLM call failed ({e}). Is the model pulled? `ollama pull {model}`. Using the plain query.",
              file=sys.stderr)
        return []
    seen, out = {query.strip().lower()}, []
    for q in raw:
        q = " ".join(str(q).split())
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    out = out[:n]
    if out:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        cache[key] = out
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
