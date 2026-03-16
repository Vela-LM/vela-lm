"""
web_crawler.py — Crawl raw text from web sources.

This module handles fetching web pages and extracting raw text content
from URLs, sitemaps, and seed lists.
"""

import requests
from typing import List, Iterator

# TODO: Add support for robots.txt compliance
# TODO: Implement rate limiting and polite crawling delays
# TODO: Add proxy rotation support
# TODO: Implement async crawling with aiohttp for better throughput


class WebCrawler:
    """Fetches raw HTML content from web sources."""

    def __init__(self, user_agent: str = "VelaLM-Crawler/1.0", timeout: int = 10):
        """
        Initialize the crawler.

        Args:
            user_agent: HTTP User-Agent header string.
            timeout: Request timeout in seconds.
        """
        self.user_agent = user_agent
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.user_agent})

    def fetch(self, url: str) -> str:
        """
        Fetch raw HTML from a single URL.

        Args:
            url: The URL to fetch.

        Returns:
            Raw HTML string, or empty string on failure.

        TODO: Add retry logic with exponential backoff.
        """
        # TODO: Implement
        raise NotImplementedError

    def crawl_urls(self, urls: List[str]) -> Iterator[dict]:
        """
        Crawl a list of URLs and yield result dicts.

        Args:
            urls: List of URLs to crawl.

        Yields:
            Dicts with keys: url, html, status_code, error.

        TODO: Implement breadth-first or depth-first crawl strategy.
        """
        # TODO: Implement
        raise NotImplementedError

    def crawl_sitemap(self, sitemap_url: str) -> Iterator[dict]:
        """
        Parse a sitemap XML and crawl all listed URLs.

        Args:
            sitemap_url: URL pointing to a sitemap.xml file.

        Yields:
            Dicts with keys: url, html, status_code, error.

        TODO: Handle nested sitemaps (sitemap index files).
        """
        # TODO: Implement
        raise NotImplementedError
