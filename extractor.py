"""
Content extractor for documentation pages.
Extracts main content, ignoring navbars, sidebars, footers.
Optimized for finance/investor education content: tables, definitions, metrics.
"""

from bs4 import BeautifulSoup, NavigableString, Tag
from typing import List, Tuple

# Chunking config: finance content benefits from smaller, precise chunks
CHUNK_SIZE = 550
CHUNK_OVERLAP = 100

# Preferred main content containers (in order of preference)
# div.document = Sphinx | main/article = investor.gov, SEC
MAIN_SELECTORS = [
    'div[role="main"]',
    "div.document",
    "main",
    "article",
    "div.section",
    "div#content",
    "div.content",
    "div.main",
    ".main-content",
    ".content-area",
    "body",
]

# Elements to remove (navigation, scripts, styles)
REMOVE_SELECTORS = [
    "nav",
    "header",
    "footer",
    "aside",
    "script",
    "style",
    ".sidebar",
    ".navigation",
    ".nav",
    "#sidebar",
    "#navigation",
    ".footer",
    ".header",
]


def _get_main_container(soup: BeautifulSoup) -> Tag:
    """Find the main content container."""
    for selector in MAIN_SELECTORS:
        elem = soup.select_one(selector)
        if elem and elem.get_text(strip=True):
            return elem
    return soup.body if soup.body else soup


def _clean_element(elem: Tag) -> None:
    """Remove navigation, scripts, styles from element in-place."""
    for selector in REMOVE_SELECTORS:
        for node in elem.select(selector):
            node.decompose()


def _get_text_from_node(node) -> str:
    """Extract clean text from a node."""
    if isinstance(node, NavigableString):
        return str(node).strip()
    if node.name in ("script", "style"):
        return ""
    return node.get_text(separator=" ", strip=True)


def _extract_table_text(table: Tag) -> str:
    """Extract table as readable text (rows as lines, cells separated)."""
    rows = []
    for tr in table.find_all("tr"):
        cells = [td.get_text(separator=" ", strip=True) for td in tr.find_all(["th", "td"])]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows) if rows else ""


def _split_by_headings(container: Tag) -> List[Tuple[str, str]]:
    """
    Split content by headings (h1, h2, h3).
    Includes tables for finance data (metrics, fees, comparisons).
    Returns list of (section_title, section_body) tuples.
    """
    sections: List[Tuple[str, str]] = []
    current_title = ""
    current_body_parts: List[str] = []

    heading_tags = {"h1", "h2", "h3"}
    content_tags = ["p", "pre", "li", "dt", "dd", "blockquote", "table"]

    def flush_section():
        nonlocal current_body_parts
        body = " ".join(current_body_parts).strip()
        if body or current_title:
            sections.append((current_title or "Introduction", body))
        current_body_parts = []

    for elem in container.find_all(["h1", "h2", "h3"] + content_tags):
        if elem.name in heading_tags:
            flush_section()
            current_title = _get_text_from_node(elem)
            current_body_parts = []
        elif elem.name == "table":
            text = _extract_table_text(elem)
            if text:
                current_body_parts.append(text)
        else:
            text = _get_text_from_node(elem)
            if text:
                current_body_parts.append(text)

    flush_section()
    return sections


def _find_sentence_boundary(text: str, max_pos: int) -> int:
    """Find best cut position at or before max_pos (prefer sentence end, then space)."""
    search = text[: max_pos + 1]
    for sep in ".!?\n":
        idx = search.rfind(sep)
        if idx >= max_pos // 2:
            return idx + 1
    idx = search.rfind(" ")
    return (idx + 1) if idx > 0 else max_pos


def _chunk_large_section(
    title: str,
    body: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Tuple[str, str]]:
    """
    Split large sections into overlapping chunks.
    Splits at sentence boundaries when possible for cleaner retrieval.
    """
    if len(body) <= chunk_size:
        return [(title, body)] if body else []

    chunks: List[Tuple[str, str]] = []
    start = 0
    step = chunk_size - overlap

    while start < len(body):
        end = min(start + chunk_size, len(body))
        if end < len(body):
            end = _find_sentence_boundary(body, end)
        chunk_text = body[start:end].strip()
        if chunk_text:
            chunks.append((title, chunk_text))
        start += step

    return chunks


def extract_sections(html: str, url: str = "") -> List[Tuple[str, str]]:
    """
    Extract documentation sections from HTML.
    Returns list of (section_title, content) tuples.
    """
    soup = BeautifulSoup(html, "html.parser")
    main = _get_main_container(soup)
    _clean_element(main)

    sections = _split_by_headings(main)
    result: List[Tuple[str, str]] = []

    for title, body in sections:
        if not body:
            continue
        sub_chunks = _chunk_large_section(title, body, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        result.extend(sub_chunks)

    return result


def extract_from_url(html: str, url: str) -> List[Tuple[str, str]]:
    """
    Alias for extract_sections with URL for consistency.
    """
    return extract_sections(html, url)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python extractor.py <html_file>")
        sys.exit(1)

    with open(sys.argv[1], "r", encoding="utf-8") as f:
        html = f.read()

    sections = extract_sections(html)
    print(f"Extracted {len(sections)} sections:")
    for i, (title, body) in enumerate(sections[:5]):
        print(f"\n--- Section {i + 1}: {title} ---")
        print(body[:200] + "..." if len(body) > 200 else body)
