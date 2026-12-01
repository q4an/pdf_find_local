"""Embedding model: a ready-made multilingual model, run locally with fastembed (ONNX, no torch).

The model is downloaded once on first use, then everything works offline.
Change it in settings.json: {"model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"}
(faster, but reads only the first ~128 tokens of a chunk; lower chunk_words to ~80 with it).
NAME changes with the model, so index.py re-embeds all books automatically.

Contract used by index.py / search.py:
    embed_passages(texts) -> (n, dim) array, rows L2-normalised
    embed_query(text)     -> (dim,) array, L2-normalised
"""
import os

import numpy as np

from common import load_settings

# Default: small and fast; indexes made with it stay valid.
# Better but ~5x slower to index: "intfloat/multilingual-e5-large" (1024 dim, 512 tokens).
DEFAULT_MODEL = "intfloat/multilingual-e5-small"  # 384 dim, 512 tokens, Turkish + English
CUSTOM = {"intfloat/multilingual-e5-small": 384}   # ONNX models fastembed does not list: {name: dim}
MODEL = load_settings().get("model", DEFAULT_MODEL)
NAME = f"fastembed:{MODEL}"

# Not /tmp: on many systems it is a RAM disk and the model is 0.5-2 GB.
CACHE_DIR = os.path.expanduser("~/.cache/fastembed")

_model = None


def _load():
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        if MODEL in CUSTOM and MODEL not in {m["model"] for m in TextEmbedding.list_supported_models()}:
            from fastembed.common.model_description import ModelSource, PoolingType
            TextEmbedding.add_custom_model(
                model=MODEL, pooling=PoolingType.MEAN, normalization=True, sources=ModelSource(hf=MODEL),
                dim=CUSTOM[MODEL], model_file="onnx/model.onnx")
        # ONNX threads: one model copy, several cores (a second copy would cost ~2 GB RAM more).
        _model = TextEmbedding(MODEL, threads=int(load_settings().get("threads", 4)), cache_dir=CACHE_DIR)
    return _model


def _prefix(kind):
    # E5 models were trained with these prefixes; other models use none.
    return {"query": "query: ", "passage": "passage: "}[kind] if "e5" in MODEL.lower() else ""


def _normalise(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12)


def embed_passages(texts):
    p = _prefix("passage")
    return _normalise(list(_load().embed([p + t for t in texts], batch_size=16)))


def embed_query(text):
    return _normalise(next(iter(_load().embed([_prefix("query") + text]))))
