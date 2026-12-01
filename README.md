# pdf_find_local

Search your own PDF library offline. Hybrid search: keyword (BM25) plus meaning (a ready-made multilingual
embedding model, English + Turkish and more), merged with reciprocal rank fusion. Optional: a small local LLM
adds related searches. No cloud, no API keys. Everything runs on your machine.

## Setup
```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp settings.example.json settings.json            # put your PDF folders in "resources" (or: python resource.py add <folder>)
.venv/bin/python index.py                         # first run downloads the model, then indexes (slow once, incremental later)
.venv/bin/python search.py "gradient descent convergence"
```
Needs Python 3.10+. Uses `fastembed` (ONNX, no PyTorch). Scanned PDFs: `ocr.py` (optional, `pip install easyocr`).

## Search
```
search.py "query"                 hybrid search, top 8
search.py "query" -k 15           more results
search.py "query" --book rudin    only files whose path contains "rudin"
search.py "query" --keyword       keyword only   (--semantic: meaning only)
search.py "query" --image         save result pages as PNG
search.py "query" -x              + 8 related searches from a local LLM (-x 10 for ten)
```

## Settings (`settings.json`, all optional)
| Key | Default | Meaning |
|---|---|---|
| `model` | `intfloat/multilingual-e5-small` | embedding model; `intfloat/multilingual-e5-large` is better but about 5x slower to index |
| `threads` | `4` | CPU threads for embedding |
| `chunk_words` / `overlap_words` | `180` / `40` | text chunk size |
| `llm_model` | `qwen2.5:3b` | Ollama model for `-x` |

Changing `model` re-indexes automatically.

## Related searches with a local LLM (`-x`)
Install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b` (about 2 GB, fits a 4 GB GPU).
If Ollama is not running, `-x` prints a warning and searches the plain query. Related searches are cached.

## Files
`index.py` indexes, `search.py` searches, `embedder.py` is the model, `llm.py` the query expansion,
`resource.py` manages folders. Generated data (`veri/`, `metin/`, `transkript/`, `settings.json`) stays on
your disk and is git-ignored.
