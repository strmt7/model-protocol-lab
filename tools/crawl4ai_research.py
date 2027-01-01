"""Bounded local research crawling; remote content is untrusted source material.

This product includes software developed by UncleCode (https://x.com/unclecode)
as part of the Crawl4AI project (https://github.com/unclecode/crawl4ai).

Adapted from strmt7/FlitzZip tools/crawl4ai_research.py (MIT).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING or __package__:
    from tools.crawl4ai_tool import _EGRESS_OPT_OUTS, ATTRIBUTION, ROOT, VERSION, text_identity
else:
    from crawl4ai_tool import _EGRESS_OPT_OUTS, ATTRIBUTION, ROOT, VERSION, text_identity


def _pin_egress_env() -> None:
    """Force egress opt-outs before any crawl4ai import (BH27 D-6).

    The normal route runs under crawl4ai_tool's scrubbed env, but
    this module is also a standalone entry
    (``python -m tools.crawl4ai_research doctor``) inheriting the
    ambient env: crawl4ai's litellm transitive must not fetch its
    cost map or see provider credentials. Provider namespaces are
    stripped whole and the eight opt-outs forced, mirroring the
    hub pin discipline; proxy/index config (host egress) stays.
    """
    prefixes = (
        "ANTHROPIC_",
        "AZURE_",
        "GEMINI_",
        "HF_",
        "HUGGINGFACE_",
        "LITELLM_",
        "OPENAI_",
        "TRANSFORMERS_",
    )
    for name in list(os.environ):
        if name.upper().startswith(prefixes) or name.upper() in _EGRESS_OPT_OUTS:
            del os.environ[name]
    os.environ.update(_EGRESS_OPT_OUTS)


MAX_MARKDOWN_BYTES = 2 * 1024 * 1024
SITES = ROOT / "tools/crawl4ai_sites.json"


def crawler() -> Any:
    """Create the crawler owner using the reviewed Crawl4AI package.

    Returns
    -------
    AsyncWebCrawler
        Unentered owner using the upstream browser defaults.

    Raises
    ------
    ValueError
        The installed Crawl4AI version differs from the reviewed pin.
    """
    _pin_egress_env()
    if importlib.metadata.version("crawl4ai") != VERSION:
        raise ValueError("Crawler version does not match the reviewed integration")
    from crawl4ai import AsyncWebCrawler

    return AsyncWebCrawler()


def inspect_result(result: Any, marker: str = "") -> dict[str, Any]:
    """Check the native crawl result for usable evidence.

    Parameters
    ----------
    result
        Native Crawl4AI result with HTTP status and extracted Markdown.
    marker
        Optional case-insensitive substring expected in the extracted content.

    Returns
    -------
    dict[str, Any]
        Status, content length and digest, marker result, and a limited error
        message when the result has an error, challenge, or unusable extraction.
    """
    markdown = str(result.markdown.raw_markdown) if result.markdown else ""
    content = markdown.encode("utf-8")
    lowered = markdown.casefold()
    marker_found = not marker or marker.casefold() in lowered
    status = int(result.status_code or 0)
    valid = (
        bool(result.success)
        and 200 <= status < 300
        and 200 <= len(content) <= MAX_MARKDOWN_BYTES
        and marker_found
        and not any(
            text in lowered[:2000]
            for text in ("verify you are human", "checking your browser", "just a moment...")
        )
    )
    return {
        "success": valid,
        "native_success": bool(result.success),
        "http_status": status,
        "markdown_bytes": len(content),
        "markdown_sha256": hashlib.sha256(content).hexdigest(),
        "expected_content": marker_found,
        "error": str(result.error_message or "")[:500] if not valid else "",
    }


async def fetch(owner: Any, url: str, marker: str = "") -> dict[str, Any]:
    """Crawl one URL under the qualification lane's limits.

    Parameters
    ----------
    owner
        Entered crawler owner that performs the fetch using upstream defaults.
    url
        Source URL to fetch without reusing a cached page.
    marker
        Optional case-insensitive substring expected in the extracted content.

    Returns
    -------
    dict[str, Any]
        Per-page evidence with source URL, elapsed seconds, and extraction
        metadata or a bounded error. Crawl4AI checks the site's robots rules.
    """
    _pin_egress_env()
    from crawl4ai import CacheMode, CrawlerRunConfig

    started = time.monotonic()
    row = {"url": url, "success": False}
    try:
        config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS, check_robots_txt=True)
        result = await asyncio.wait_for(owner.arun(url=url, config=config), timeout=45)
        row.update(inspect_result(result, marker))
    except (ValueError, OSError) as error:
        row["error"] = str(error)[:500]
    row["seconds"] = round(time.monotonic() - started, 3)
    return row


def source_identity() -> dict[str, str]:
    """Return normalized SHA-256 digests for the crawler integration and its inputs."""
    paths = (
        "tools/crawl4ai_tool.py",
        "tools/crawl4ai_research.py",
        "tools/requirements/crawl4ai.txt",
        "tools/crawl4ai_sites.json",
    )
    return {path: text_identity(ROOT / path) for path in paths}


def _load_sites(path: Path = SITES) -> list[dict[str, str]]:
    """Load and validate the qualification site manifest."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("crawl4ai sites manifest is unreadable") from error
    if (
        not isinstance(payload, dict)
        or set(payload) != {"purpose", "schema", "sites"}
        or not isinstance(payload["purpose"], str)
        or not payload["purpose"].strip()
        or payload["schema"] != 1
    ):
        raise ValueError("crawl4ai sites manifest schema is invalid")
    sites = payload["sites"]
    if not isinstance(sites, list) or len(sites) < 20:
        raise ValueError("crawl4ai sites manifest needs at least 20 sites")
    urls: set[str] = set()
    for site in sites:
        if not isinstance(site, dict) or set(site) != {"url", "marker"}:
            raise ValueError("crawl4ai site entry is malformed")
        url, marker = site["url"], site["marker"]
        parsed = urlsplit(url) if isinstance(url, str) else None
        if (
            parsed is None
            or parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or not isinstance(marker, str)
            or not marker.strip()
        ):
            raise ValueError("crawl4ai site entry is malformed")
        if url in urls:
            raise ValueError("crawl4ai sites manifest repeats a URL")
        urls.add(url)
    return sites


async def execute(args: argparse.Namespace) -> int:
    """Run the smoke check or multi-source qualification specified by ``args``.

    Return zero when the selected lane passes and one when it fails. Qualification
    writes one new JSON receipt with the observed outcomes.
    """
    _pin_egress_env()
    if args.command == "doctor":
        from crawl4ai import CacheMode, CrawlerRunConfig

        async with crawler() as owner:
            result = await asyncio.wait_for(
                owner.arun(
                    url=(
                        "raw:<html><body><h1>model-protocol-lab crawler contract</h1>"
                        "<p>Local extraction.</p></body></html>"
                    ),
                    config=CrawlerRunConfig(cache_mode=CacheMode.DISABLED, word_count_threshold=0),
                ),
                timeout=45,
            )
        passed = result.success and "model-protocol-lab crawler contract" in str(result.markdown)
        print(
            json.dumps(
                {
                    "doctor_passed": bool(passed),
                    "version": VERSION,
                    "browser_configuration": "upstream-default",
                }
            )
        )
        return 0 if passed else 1
    sites = _load_sites()
    rows = []
    before = source_identity()
    async with crawler() as owner:
        for site in sites:
            row = await fetch(owner, site["url"], site["marker"])
            rows.append(row)
            print(json.dumps(row), flush=True)
    successful_domains = {urlsplit(row["url"]).hostname for row in rows if row["success"]}
    qualified = len(successful_domains) >= 20 and before == source_identity()
    receipt = {
        "schema": 1,
        "completed_utc": datetime.now(UTC).isoformat(),
        "version": VERSION,
        "browser_configuration": "upstream-default",
        "robots_checked": True,
        "custom_browser_overrides": False,
        "source_identity": before,
        "attempted": len(rows),
        "successful_domains": len(successful_domains),
        "qualified": qualified,
        "results": rows,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with args.receipt.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, indent=2)
        output.write("\n")
    print(
        json.dumps({key: receipt[key] for key in ("attempted", "successful_domains", "qualified")}),
        flush=True,
    )
    return 0 if qualified else 1


def main() -> int:
    """Parse the research command and return the selected lane's exit status."""
    parser = argparse.ArgumentParser(description=__doc__, epilog=ATTRIBUTION)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    qualify = commands.add_parser("qualify")
    qualify.add_argument(
        "--receipt",
        type=Path,
        required=True,
        help="New local JSON evidence file; never overwrite",
    )
    return asyncio.run(execute(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
