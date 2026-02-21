"""
RAG pipeline: embed query, retrieve top chunks, generate answer with Ollama.
"""

from typing import Tuple, List
from retriever import retrieve


SYSTEM_PROMPT = """You are a financial/investment documentation assistant. Use ONLY the provided context to answer.
Rules:
- Answer concisely and accurately based on the context. Cite specific numbers, terms, or definitions when relevant.
- If the context does not contain the answer, say "I don't know" or "The context doesn't contain this information."
- Do not make up information, fees, or regulations. Stick to what is in the context."""


def build_context(chunks: List[Tuple[dict, float]]) -> str:
    """Build context string from retrieved chunks."""
    parts = []
    for i, (doc, _) in enumerate(chunks, 1):
        title = doc.get("section_title", "")
        content = doc.get("content", "")
        url = doc.get("url", "")
        parts.append(f"[{i}] {title}\n{content}\n(Source: {url})")
    return "\n\n---\n\n".join(parts)


def build_prompt(query: str, context: str) -> str:
    """Build the full prompt for the LLM."""
    return f"""{SYSTEM_PROMPT}

Context:
{context}

Question: {query}

Answer:"""


def query_rag(
    user_query: str,
    top_k: int = 5,
    model: str = "llama3.1",
    db_path: str = "rag.db",
) -> Tuple[str, List[str]]:
    """
    Run RAG pipeline: retrieve -> prompt -> generate.
    Returns (answer, list of source URLs).
    """
    import ollama

    chunks = retrieve(user_query, top_k=top_k, db_path=db_path)

    if not chunks:
        return (
            "No relevant documentation found. Please index some documents first.",
            [],
        )

    context = build_context(chunks)
    prompt = build_prompt(user_query, context)

    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        err_msg = str(e)
        if "not found" in err_msg.lower() or "404" in err_msg:
            return (
                f"Model '{model}' not found. Run: ollama pull {model.split(':')[0]}",
                [],
            )
        raise

    answer = response["message"]["content"]

    # Collect unique source URLs
    source_urls = list(dict.fromkeys(doc["url"] for doc, _ in chunks if doc.get("url")))

    return answer.strip(), source_urls


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "What is Python?"
    answer, sources = query_rag(q)
    print("Answer:", answer)
    print("\nSources:", sources)
