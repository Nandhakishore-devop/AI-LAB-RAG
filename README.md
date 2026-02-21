# Local RAG System

A production-ready, fully offline RAG (Retrieval-Augmented Generation) system using Ollama, SQLite, and Python.

## Requirements

- **Ollama** running locally with:
  - `llama3.1` or `llama3` (LLM)
  - `nomic-embed-text` (embeddings)

Ensure Ollama is running, then pull the required models:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

Use `--model phi3` or `--model gemma3:1b` if you have other models.

## Install

```bash
pip install -r requirements.txt
```

## Usage

### 1. Index documentation

Crawl and index finance docs (default: FRED API - Federal Reserve Economic Data):

```bash
python main.py index
```

Custom URL and options:

```bash
python main.py index https://fred.stlouisfed.org/docs/api/fred/ --max-pages 50 --clear
```

For investor education (if accessible): `https://www.investor.gov/introduction-investing`

### 2. Query

```bash
python main.py query "How do I get economic data from the FRED API?"
```

```bash
python main.py query "What is the series observations endpoint?"
```

## Project Structure

| File        | Purpose                                      |
|-------------|----------------------------------------------|
| `crawler.py`| Crawls docs, same-domain links, up to 50 pages |
| `extractor.py` | Extracts main content, chunks by headings |
| `database.py`  | SQLite schema, insert/query documents      |
| `embedder.py`  | Ollama embeddings, BLOB conversion         |
| `retriever.py` | Cosine similarity, top-k retrieval         |
| `rag.py`       | RAG pipeline: retrieve → prompt → generate |
| `main.py`      | CLI: index and query commands              |

## Database

SQLite `rag.db` with table:

```sql
documents(id, url, section_title, content, embedding BLOB)
```

## Dependencies

- `sqlite3` (stdlib)
- `urllib.parse` (stdlib)
- `ollama` – Ollama API
- `numpy` – embeddings
- `requests` – HTTP
- `beautifulsoup4` – HTML parsing

No LangChain. No external vector DBs.
