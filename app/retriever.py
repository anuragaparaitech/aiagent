import numpy as np
from pymongo import MongoClient
from app import config
from app.embeddings import embed_query

_col = MongoClient(config.MONGODB_URI)[config.DB_NAME]["chunks"]
_docs, _matrix = [], None


def _load():
    """Load all chunks into memory once (fine for a demo-sized dataset)."""
    global _docs, _matrix
    _docs = list(_col.find({}, {"text": 1, "source": 1, "embedding": 1}))
    _matrix = np.array([d["embedding"] for d in _docs], dtype=np.float32)


def retrieve(question: str, k: int = config.TOP_K) -> list[dict]:
    if _matrix is None:
        _load()
    q = np.array(embed_query(question), dtype=np.float32)
    scores = _matrix @ q                      # cosine similarity (vectors are normalized)
    top = np.argsort(scores)[::-1][:k]
    return [
        {"text": _docs[i]["text"], "source": _docs[i]["source"], "score": float(scores[i])}
        for i in top
    ]