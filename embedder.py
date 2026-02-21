"""
Embedding module using Ollama nomic-embed-text.
Converts embeddings to numpy float32 and stores as BLOB.
"""

import numpy as np
from typing import List, Union

EMBEDDING_MODEL = "nomic-embed-text"


def get_embedding(text: str, model: str = EMBEDDING_MODEL) -> np.ndarray:
    """
    Get embedding for a single text using Ollama.
    Returns numpy float32 array.
    """
    import ollama

    response = ollama.embeddings(model=model, prompt=text)
    embedding = response["embedding"]
    return np.array(embedding, dtype=np.float32)


def get_embeddings_batch(
    texts: List[str],
    model: str = EMBEDDING_MODEL,
) -> List[np.ndarray]:
    """
    Get embeddings for multiple texts.
    Ollama embeddings() accepts a single prompt, so we call sequentially.
    For production, consider batching at a higher level.
    """
    return [get_embedding(t, model) for t in texts]


def embedding_to_blob(embedding: np.ndarray) -> bytes:
    """Convert numpy float32 array to BLOB for SQLite storage."""
    return embedding.astype(np.float32).tobytes()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    """Convert BLOB from SQLite back to numpy float32 array."""
    return np.frombuffer(blob, dtype=np.float32)


if __name__ == "__main__":
    test_text = "Python is a programming language."
    emb = get_embedding(test_text)
    print(f"Embedding shape: {emb.shape}, dtype: {emb.dtype}")

    blob = embedding_to_blob(emb)
    restored = blob_to_embedding(blob)
    print(f"Blob size: {len(blob)} bytes")
    print(f"Restored matches: {np.allclose(emb, restored)}")
