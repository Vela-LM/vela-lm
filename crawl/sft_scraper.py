"""
sft_scraper.py — Scrape Q&A pairs for supervised fine-tuning (SFT).

Targets structured Q&A sources (Stack Exchange, Reddit, FAQ pages, etc.)
and extracts (instruction, response) pairs for SFT dataset construction.
"""

from typing import List, Iterator, Optional

# TODO: Add Stack Exchange Data Dump parser
# TODO: Add Reddit pushshift scraper (PRAW or raw dumps)
# TODO: Filter answers by score/quality threshold
# TODO: Add deduplication pass on scraped pairs


class SFTScraper:
    """Base class for SFT data scrapers."""

    def scrape(self, source: str) -> Iterator[dict]:
        """
        Scrape Q&A pairs from a given source.

        Args:
            source: URL or file path to scrape from.

        Yields:
            Dicts with keys: 'instruction', 'response', 'source', 'score'.

        TODO: Implement in subclasses for each data source.
        """
        raise NotImplementedError


class StackExchangeScraper(SFTScraper):
    """Scrape Q&A pairs from Stack Exchange sites."""

    def __init__(self, site: str = "stackoverflow", min_score: int = 5):
        """
        Initialize the Stack Exchange scraper.

        Args:
            site: Stack Exchange site name (e.g., 'stackoverflow', 'math').
            min_score: Minimum answer score to include.
        """
        self.site = site
        self.min_score = min_score

    def scrape(self, source: str) -> Iterator[dict]:
        """
        Scrape from a Stack Exchange XML data dump or API.

        Args:
            source: Path to extracted XML dump directory or API base URL.

        Yields:
            Dicts with keys: 'instruction', 'response', 'source', 'score'.

        TODO: Parse Posts.xml to extract question/answer pairs.
        TODO: Join questions with their accepted answers preferentially.
        """
        # TODO: Implement
        raise NotImplementedError


class FAQScraper(SFTScraper):
    """Scrape Q&A pairs from FAQ-style web pages."""

    def __init__(self, min_answer_length: int = 50):
        """
        Initialize the FAQ scraper.

        Args:
            min_answer_length: Minimum character length for a valid answer.
        """
        self.min_answer_length = min_answer_length

    def scrape(self, source: str) -> Iterator[dict]:
        """
        Scrape Q&A pairs from an FAQ page URL.

        Args:
            source: URL of the FAQ page.

        Yields:
            Dicts with keys: 'instruction', 'response', 'source', 'score'.

        TODO: Use CSS selectors to target FAQ schema markup (schema.org/FAQPage).
        TODO: Fall back to heuristic heading+paragraph extraction.
        """
        # TODO: Implement
        raise NotImplementedError


def build_sft_dataset(scrapers: List[SFTScraper], sources: List[str], output_path: str) -> None:
    """
    Run multiple scrapers over their respective sources and write a JSONL SFT dataset.

    Args:
        scrapers: List of SFTScraper instances.
        sources: Corresponding list of source URLs or paths.
        output_path: Path to write the output JSONL file.

    TODO: Add deduplication of (instruction, response) pairs.
    TODO: Shuffle output and apply train/val split.
    """
    # TODO: Implement
    raise NotImplementedError
