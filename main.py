"""
Main entrypoint for the RAG system.
Supports: index (crawl + embed) and query (RAG).
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from crawler import crawl, fetch_page
from extractor import extract_sections
from database import init_db, insert_documents_batch, get_document_count, clear_documents
from embedder import get_embedding, embedding_to_blob
from rag import query_rag


DB_PATH = "rag.db"
MAX_PAGES = 50


def index(start_url: str, max_pages: int = MAX_PAGES, clear: bool = False) -> None:
    """
    Crawl documentation, extract sections, embed, and store in SQLite.
    """
    print(f"Indexing from: {start_url}")
    print(f"Max pages: {max_pages}")

    init_db(DB_PATH)
    if clear:
        clear_documents(DB_PATH)
        print("Cleared existing documents.")

    urls = crawl(start_url, max_pages=max_pages)
    if not urls:
        print("No pages crawled. Exiting.")
        return

    all_docs: list[tuple] = []
    for url in urls:
        html = fetch_page(url)
        if not html:
            continue
        sections = extract_sections(html, url)
        for title, content in sections:
            if not content.strip():
                continue
            # Embed and convert to blob
            try:
                emb = get_embedding(content)
                blob = embedding_to_blob(emb)
                all_docs.append((url, title, content, blob))
            except Exception as e:
                print(f"  [WARN] Embedding failed for section '{title[:30]}...': {e}")

    if all_docs:
        insert_documents_batch(all_docs, DB_PATH)
        print(f"\nIndexed {len(all_docs)} chunks from {len(urls)} pages.")
    else:
        print("No documents to index.")


def query(user_query: str, model: str = "llama3.1") -> None:
    """Run RAG query and print answer with sources."""
    answer, sources = query_rag(user_query, top_k=5, model=model, db_path=DB_PATH)
    print("\n--- Answer ---\n")
    print(answer)
    print("\n--- Sources ---")
    for url in sources:
        print(f"  {url}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local RAG system with Ollama and SQLite"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Index command
    idx_parser = subparsers.add_parser("index", help="Crawl and index documentation")
    idx_parser.add_argument(
        "url",
        nargs="?",
        default="https://fred.stlouisfed.org/docs/api/fred/",
        help="Start URL to crawl",
    )
    idx_parser.add_argument(
        "--max-pages",
        type=int,
        default=MAX_PAGES,
        help=f"Max pages to crawl (default: {MAX_PAGES})",
    )
    idx_parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing documents before indexing",
    )

    # Query command
    q_parser = subparsers.add_parser("query", help="Query the RAG system")
    q_parser.add_argument(
        "query",
        nargs="?",
        help="Question to ask (or read from stdin)",
    )
    q_parser.add_argument(
        "--model",
        default="llama3.1",
        help="Ollama model for generation (default: llama3.1)",
    )

    args = parser.parse_args()

    if args.command == "index":
        index(args.url, max_pages=args.max_pages, clear=args.clear)
    elif args.command == "query":
        if args.query:
            q = args.query
        elif sys.stdin.isatty():
            q = input("Enter your question: ").strip()
        else:
            q = sys.stdin.read().strip()
        if not q:
            print("No query provided.")
            sys.exit(1)
        query(q, model=args.model)


if __name__ == "__main__":
    main()
