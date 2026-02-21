"""
Web crawler for documentation sites.
Crawls internal links (same domain only) with configurable page limit.
"""

import requests
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from typing import Set, List, Optional
import time

# Crawler configuration
REQUEST_TIMEOUT = 15
REQUEST_DELAY = 0.5  # Be polite to servers
MAX_PAGES = 50
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"


def get_domain(url: str) -> str:
    """Extract domain from URL for same-domain filtering."""
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def is_same_domain(url: str, base_domain: str) -> bool:
    """Check if URL belongs to the same domain as base."""
    parsed = urlparse(url)
    base_parsed = urlparse(base_domain)
    return parsed.netloc == base_parsed.netloc and parsed.scheme == base_parsed.scheme


def extract_links(html: str, base_url: str, base_domain: str) -> Set[str]:
    """
    Extract same-domain links from HTML.
    Returns absolute URLs only.
    """
    soup = BeautifulSoup(html, "html.parser")
    links: Set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("javascript:"):
            continue

        absolute_url = urljoin(base_url, href)
        # Remove fragment
        absolute_url = absolute_url.split("#")[0]

        if is_same_domain(absolute_url, base_domain):
            links.add(absolute_url)

    return links


def fetch_page(url: str) -> Optional[str]:
    """
    Fetch page content with timeout and error handling.
    Returns HTML string or None on failure.
    """
    try:
        response = requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
            allow_redirects=True,
        )
        response.raise_for_status()
        response.encoding = response.apparent_encoding or "utf-8"
        return response.text
    except requests.RequestException as e:
        print(f"  [WARN] Failed to fetch {url}: {e}")
        return None


def crawl(
    start_url: str,
    max_pages: int = MAX_PAGES,
    timeout: int = REQUEST_TIMEOUT,
) -> List[str]:
    """
    Crawl documentation site starting from start_url.
    Returns list of successfully fetched URLs (up to max_pages).
    """
    base_domain = get_domain(start_url)
    visited: Set[str] = set()
    to_visit: List[str] = [start_url]
    fetched_urls: List[str] = []

    while to_visit and len(fetched_urls) < max_pages:
        url = to_visit.pop(0)

        if url in visited:
            continue
        visited.add(url)

        html = fetch_page(url)
        if html is None:
            continue

        fetched_urls.append(url)
        print(f"  [OK] Crawled ({len(fetched_urls)}/{max_pages}): {url}")

        # Extract and queue new links; prioritize same-path links (e.g. tutorial)
        new_links = extract_links(html, url, base_domain)
        current_path = urlparse(url).path.rsplit("/", 1)[0] or "/"
        unseen = [l for l in new_links if l not in visited and l not in to_visit]
        same_path = [l for l in unseen if urlparse(l).path.startswith(current_path)]
        other = [l for l in unseen if l not in same_path]
        to_visit = same_path + to_visit + other

        time.sleep(REQUEST_DELAY)

    return fetched_urls


if __name__ == "__main__":
    import sys

    url = sys.argv[1] if len(sys.argv) > 1 else "https://fred.stlouisfed.org/docs/api/fred/"
    print(f"Crawling from: {url}")
    urls = crawl(url, max_pages=5)
    print(f"\nCrawled {len(urls)} pages:")
    for u in urls:
        print(f"  - {u}")
