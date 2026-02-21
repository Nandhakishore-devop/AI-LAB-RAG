"""
Retrieval module using cosine similarity.
Fetches documents from SQLite and returns top-k by similarity.
"""

import numpy as np
from typing import List, Tuple
from database import get_all_documents
from embedder import blob_to_embedding, get_embedding


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def retrieve(
    query: str,
    top_k: int = 5,
    min_score: float = 0.0,
    db_path: str = "rag.db",
) -> List[Tuple[dict, float]]:
    """
    Embed query, compute cosine similarity with all stored embeddings,
    return top_k (document_dict, score) pairs above min_score.
    """
    query_embedding = get_embedding(query)
    documents = get_all_documents(db_path)

    if not documents:
        return []

    scored: List[Tuple[dict, float]] = []
    for doc in documents:
        if doc["embedding"] is None:
            continue
        emb = blob_to_embedding(doc["embedding"])
        score = cosine_similarity(query_embedding, emb)
        if score >= min_score:
            scored.append((dict(doc), score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "How do I define a function?"
    results = retrieve(q, top_k=3)
    print(f"Query: {q}")
    print(f"Top {len(results)} results:")
    for doc, score in results:
        print(f"  [{score:.4f}] {doc['section_title'][:50]}... | {doc['url']}")
