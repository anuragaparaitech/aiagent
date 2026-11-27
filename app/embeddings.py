import time
import numpy as np
from google import genai
from google.genai import types
from app import config

client = genai.Client(
    api_key=config.GEMINI_API_KEY,
    http_options=types.HttpOptions(api_version="v1beta"),
)


def _normalize(v):
    v = np.array(v, dtype=np.float32)
    return (v / np.linalg.norm(v)).tolist()


def embed_documents(texts: list[str], batch_size: int = 20) -> list[list[float]]:
    """Embed many chunks, in small batches to respect free-tier limits."""
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        res = client.models.embed_content(
            model=config.EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=config.EMBED_DIM,
            ),
        )
        vectors.extend(_normalize(e.values) for e in res.embeddings)
        time.sleep(1)  # be gentle with rate limits
    return vectors


def embed_query(text: str) -> list[float]:
    res = client.models.embed_content(
        model=config.EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=config.EMBED_DIM,
        ),
    )
    return _normalize(res.embeddings[0].values)