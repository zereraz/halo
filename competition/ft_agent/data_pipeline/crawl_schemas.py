"""Firecrawl schema & security guideline grounding script.

Crawls real OpenAPI, SQL, and OWASP agentic security documentation into a static
JSON artifact (`grounded_schemas.json`) so the procedural generator and offline
eval sandbox require zero network access at training or judge-eval time.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_URLS = [
    "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
    "https://swagger.io/docs/specification/v3_0/paths-and-operations/",
    "https://www.postgresql.org/docs/current/sql-select.html",
]


def crawl_with_firecrawl(urls: list[str], output_path: Path) -> None:
    api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("FIRECRAWL_API_KEY is required to run crawl_schemas.py")
    from firecrawl import FirecrawlApp  # noqa: PLC0415

    app = FirecrawlApp(api_key=api_key)
    records = []
    for url in urls:
        res = app.scrape_url(url, params={"formats": ["markdown"]})
        markdown = res.get("markdown", "") if isinstance(res, dict) else getattr(res, "markdown", "")
        records.append({"url": url, "excerpt": markdown[:4000]})
    output_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="competition/ft_agent/data_pipeline/grounded_schemas.json",
        help="Output JSON path for crawled schema references",
    )
    args = parser.parse_args()
    crawl_with_firecrawl(DEFAULT_URLS, Path(args.output))


if __name__ == "__main__":
    main()
