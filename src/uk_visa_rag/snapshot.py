"""Fetch the UK Immigration Rules once, politely, and freeze them as a dated snapshot.

The rules change several times a year, so every result in this project names the
snapshot it was measured on. A snapshot is a gzipped JSON-lines file with one record
per GOV.UK section plus a manifest holding the fetch time, each section's
``public_updated_at`` and SHA-256 checksums.

Fetching rules: robots.txt is checked first, requests are spaced by ``delay`` seconds,
and every raw API response is cached so a rerun does not hit GOV.UK again.

    uv run python -m uk_visa_rag.snapshot --out data/snapshot
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib import robotparser

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

SITE = "https://www.gov.uk"
API = SITE + "/api/content"
RULES_PATH = "/guidance/immigration-rules"
USER_AGENT = "uk-visa-rag-snapshot/0.2 (research use; one fetch per snapshot)"


def html_to_text(html: str) -> str:
    """Convert a section's HTML body to plain text, keeping paragraph breaks.

    Each block element becomes its own line, runs of blank lines collapse to one, and
    spaces inside a line collapse to one, so paragraph references such as ``SW 4.1.``
    start a line.
    """
    text = BeautifulSoup(html, "html.parser").get_text(separator="\n")
    lines = [re.sub(r"[ \t ]+", " ", ln).strip() for ln in text.splitlines()]
    out: list[str] = []
    for ln in lines:
        if ln or (out and out[-1]):
            out.append(ln)
    return "\n".join(out).strip()


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds")


def slug_of(base_path: str) -> str:
    """Section id: the last path component, e.g. ``immigration-rules-appendix-skilled-worker``."""
    return base_path.rstrip("/").rsplit("/", 1)[-1].strip("-")


@dataclass
class Fetcher:
    cache_dir: Path
    delay: float = 1.0
    timeout: int = 30

    def __post_init__(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last = 0.0
        self.fetch_times: list[float] = []  # when each response left GOV.UK (cache mtime)
        self._robots = robotparser.RobotFileParser(SITE + "/robots.txt")
        self._robots.read()

    def get(self, api_path: str) -> dict:
        """Return the JSON for *api_path*, from the cache when possible."""
        key = api_path.strip("/").replace("/", "__") + ".json"
        cached = self.cache_dir / key
        if cached.exists():
            self.fetch_times.append(cached.stat().st_mtime)
            return json.loads(cached.read_text())
        url = SITE + api_path if api_path.startswith("/api/") else API + api_path
        if not self._robots.can_fetch(USER_AGENT, url):
            raise PermissionError(f"robots.txt disallows {url}")
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        resp = self.session.get(url, timeout=self.timeout)
        self._last = time.monotonic()
        resp.raise_for_status()
        cached.write_text(resp.text)
        self.fetch_times.append(cached.stat().st_mtime)
        return resp.json()


def build_snapshot(fetcher: Fetcher) -> tuple[list[dict], dict]:
    """Fetch the index page and every linked section; return (records, manifest)."""
    root = fetcher.get(RULES_PATH)
    sections = root.get("links", {}).get("sections", [])
    records = []
    for order, sec in enumerate(sections):
        data = fetcher.get(sec["api_path"])
        html = data.get("details", {}).get("body", "") or ""
        base_path = data.get("base_path") or sec.get("base_path", "")
        records.append(
            {
                "section_id": slug_of(base_path),
                "order": order,
                "title": " ".join(data.get("title", sec.get("title", "")).split()),
                "web_url": SITE + base_path,
                "public_updated_at": data.get("public_updated_at"),
                "html_sha256": hashlib.sha256(html.encode()).hexdigest(),
                "text": html_to_text(html) if html else "",
            }
        )
    manifest = {
        "source": SITE + RULES_PATH,
        "licence": "Contains public sector information licensed under the Open Government "
        "Licence v3.0. Immigration Rules text is Crown copyright.",
        # the fetch window comes from the cache files, so rebuilding from cache keeps it
        "fetched_at": _iso(min(fetcher.fetch_times)),
        "fetched_until": _iso(max(fetcher.fetch_times)),
        "index_public_updated_at": root.get("public_updated_at"),
        "n_sections": len(records),
        "n_words": sum(len(r["text"].split()) for r in records),
        "sections": [
            {k: r[k] for k in ("section_id", "title", "public_updated_at", "html_sha256")}
            | {"n_words": len(r["text"].split())}
            for r in records
        ],
    }
    return records, manifest


def write_snapshot(records: list[dict], manifest: dict, out_dir: Path) -> Path:
    """Write ``rules_<date>.jsonl.gz`` and ``manifest_<date>.json``; return the data path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    date = manifest["fetched_at"][:10]
    path = out_dir / f"rules_{date}.jsonl.gz"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    # mtime=0 keeps the gzip bytes identical across rewrites of the same content
    with open(path, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:
        gz.write(payload)
    manifest = manifest | {
        "snapshot_id": date,
        "data_file": path.name,
        "data_sha256": hashlib.sha256(payload).hexdigest(),
    }
    (out_dir / f"manifest_{date}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def load_snapshot(path: str | Path) -> list[dict]:
    """Read a snapshot file back into a list of section records."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("data/snapshot"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/api"))
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    records, manifest = build_snapshot(Fetcher(args.cache, delay=args.delay))
    path = write_snapshot(records, manifest, args.out)
    logger.info("%d sections, %d words -> %s", len(records), manifest["n_words"], path)


if __name__ == "__main__":
    main()
