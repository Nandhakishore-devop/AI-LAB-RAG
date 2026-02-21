"""
SQLite database for RAG documents.
Stores url, section_title, content, and embedding as BLOB.
"""

import sqlite3
from typing import List, Optional
from pathlib import Path

DB_PATH = "rag.db"
TABLE_NAME = "documents"


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Get a connection to the database."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    """
    Create the documents table if it does not exist.
    """
    conn = get_connection(db_path)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT,
                section_title TEXT,
                content TEXT,
                embedding BLOB
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_url ON documents(url)"
        )
        conn.commit()
    finally:
        conn.close()


def insert_document(
    url: str,
    section_title: str,
    content: str,
    embedding: bytes,
    db_path: str = DB_PATH,
) -> int:
    """
    Insert a single document. Returns the new row id.
    """
    conn = get_connection(db_path)
    try:
        cursor = conn.execute(
            """
            INSERT INTO documents (url, section_title, content, embedding)
            VALUES (?, ?, ?, ?)
            """,
            (url, section_title, content, embedding),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def insert_documents_batch(
    documents: List[tuple],
    db_path: str = DB_PATH,
) -> int:
    """
    Insert multiple documents. Each tuple: (url, section_title, content, embedding).
    Returns count of inserted rows.
    """
    conn = get_connection(db_path)
    try:
        conn.executemany(
            """
            INSERT INTO documents (url, section_title, content, embedding)
            VALUES (?, ?, ?, ?)
            """,
            documents,
        )
        conn.commit()
        return len(documents)
    finally:
        conn.close()


def get_all_documents(db_path: str = DB_PATH) -> List[dict]:
    """
    Fetch all documents with embeddings.
    Returns list of dicts with id, url, section_title, content, embedding.
    """
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, url, section_title, content, embedding FROM documents"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_documents_without_embedding(db_path: str = DB_PATH) -> List[dict]:
    """Fetch documents that have no embedding (for backfill)."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, url, section_title, content FROM documents WHERE embedding IS NULL"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def update_embedding(doc_id: int, embedding: bytes, db_path: str = DB_PATH) -> None:
    """Update embedding for a document by id."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE documents SET embedding = ? WHERE id = ?",
            (embedding, doc_id),
        )
        conn.commit()
    finally:
        conn.close()


def get_document_count(db_path: str = DB_PATH) -> int:
    """Return total number of documents."""
    conn = get_connection(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    finally:
        conn.close()


def clear_documents(db_path: str = DB_PATH) -> None:
    """Delete all documents. Use with caution."""
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM documents")
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {DB_PATH}")
    print(f"Document count: {get_document_count()}")
