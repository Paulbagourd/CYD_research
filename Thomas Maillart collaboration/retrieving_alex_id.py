"""
Resolve OpenAlex work identifiers for entries in BibTeX files.

Example usage:
    python retrieving_alex_id.py --input export_bib/bib_exports/1_Quantum_Computing__AI_Quantum__myChapter_ref.bib --output openalex_mapping.json --mailto you@example.com
    python retrieving_alex_id.py --input export_bib/bib_exports.zip --delay 1.0 --format csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest


FIELD_SPLIT_RE = re.compile(r"\s*,\s*(?=[\w-]+\s*=)")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class BibEntry:
    entry_type: str
    key: str
    fields: Dict[str, str]
    source: str

    def get(self, field: str, default: Optional[str] = None) -> Optional[str]:
        return self.fields.get(field.lower(), default)


def iter_bibtex_blocks(text: str) -> Iterator[str]:
    idx = 0
    length = len(text)
    while idx < length:
        at_pos = text.find("@", idx)
        if at_pos == -1:
            break
        brace_start = text.find("{", at_pos)
        if brace_start == -1:
            break
        depth = 0
        pos = brace_start
        while pos < length:
            char = text[pos]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    yield text[at_pos : pos + 1]
                    idx = pos + 1
                    break
            pos += 1
        else:
            logging.warning("Unbalanced braces detected; stopping parse early.")
            break


def parse_bib_entry(block: str, source: str) -> Optional[BibEntry]:
    header_match = re.match(r"@(?P<type>[^{\s]+)\s*{\s*(?P<key>[^,]+)\s*,", block, re.DOTALL)
    if not header_match:
        logging.debug("Skipping block without valid header: %s", block[:60])
        return None

    entry_type = header_match.group("type").strip()
    key = header_match.group("key").strip()
    body = block[header_match.end() :]
    body = body.rsplit("}", 1)[0]

    fields: Dict[str, str] = {}

    for chunk in FIELD_SPLIT_RE.split(body):
        if "=" not in chunk:
            continue
        field, raw_value = chunk.split("=", 1)
        field = field.strip().lower()
        value = raw_value.strip().rstrip(",")
        if not value:
            continue
        if value[0] in ("{", '"'):
            terminator = "}" if value[0] == "{" else '"'
            if value[-1] == terminator:
                value = value[1:-1]
            else:
                value = value[1:]
        fields[field] = WHITESPACE_RE.sub(" ", value.strip())

    return BibEntry(entry_type=entry_type.lower(), key=key, fields=fields, source=source)


def load_bib_entries(path: Path) -> List[BibEntry]:
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {path}")

    entries: List[BibEntry] = []
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for member in sorted(zf.namelist()):
                if not member.lower().endswith(".bib"):
                    continue
                with zf.open(member) as handle:
                    text = handle.read().decode("utf-8", errors="ignore")
                for block in iter_bibtex_blocks(text):
                    entry = parse_bib_entry(block, source=f"{path.name}:{member}")
                    if entry:
                        entries.append(entry)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for block in iter_bibtex_blocks(text):
            entry = parse_bib_entry(block, source=str(path))
            if entry:
                entries.append(entry)
    logging.info("Parsed %d BibTeX entries from %s", len(entries), path)
    return entries


class OpenAlexClient:
    def __init__(
        self,
        mailto: Optional[str] = None,
        delay: float = 0.5,
        max_retries: int = 3,
        timeout: int = 30,
    ) -> None:
        self.base_url = "https://api.openalex.org"
        self.mailto = mailto or os.getenv("OPENALEX_MAILTO")
        self.delay = delay
        self.max_retries = max_retries
        self.timeout = timeout
        agent_email = f" ({self.mailto})" if self.mailto else ""
        self.headers = {
            "User-Agent": f"retrieving_alex_id/1.0{agent_email}".strip()
        }

    def _build_url(self, path: str, params: Optional[Dict[str, str]] = None) -> str:
        params = dict(params or {})
        if self.mailto:
            params.setdefault("mailto", self.mailto)
        query = urlparse.urlencode(params)
        return f"{self.base_url}{path}" + (f"?{query}" if query else "")

    def _request(self, path: str, params: Optional[Dict[str, str]] = None) -> Optional[dict]:
        url = self._build_url(path, params=params)
        for attempt in range(1, self.max_retries + 1):
            req = urlrequest.Request(url, headers=self.headers)
            try:
                with urlrequest.urlopen(req, timeout=self.timeout) as resp:
                    payload = resp.read().decode("utf-8")
                data = json.loads(payload)
                time.sleep(self.delay)
                return data
            except urlerror.HTTPError as exc:
                if exc.code == 404:
                    logging.debug("OpenAlex returned 404 for %s", url)
                    return None
                if exc.code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    wait_time = self.delay * attempt
                    logging.warning(
                        "OpenAlex error %s on attempt %d/%d; retrying in %.1fs",
                        exc.code,
                        attempt,
                        self.max_retries,
                        wait_time,
                    )
                    time.sleep(wait_time)
                    continue
                raise
            except urlerror.URLError as exc:
                if attempt == self.max_retries:
                    raise
                wait_time = self.delay * attempt
                logging.warning(
                    "Connection error %s on attempt %d/%d; retrying in %.1fs",
                    exc.reason,
                    attempt,
                    self.max_retries,
                    wait_time,
                )
                time.sleep(wait_time)
        return None

    def lookup_by_doi(self, doi: str) -> Optional[dict]:
        doi = normalize_doi(doi)
        if not doi:
            return None
        encoded = urlparse.quote(doi, safe="")
        return self._request(f"/works/doi:{encoded}")

    def lookup_by_arxiv(self, arxiv_id: str) -> Optional[dict]:
        arxiv_id = normalize_arxiv(arxiv_id)
        if not arxiv_id:
            return None
        encoded = urlparse.quote(arxiv_id, safe="")
        return self._request(f"/works/arXiv:{encoded}")

    def search_by_title(self, title: str, year: Optional[int], max_results: int = 5) -> Optional[dict]:
        if not title:
            return None
        params: Dict[str, str] = {"search": title, "per-page": str(max_results)}
        if year:
            params["filter"] = f"from_publication_date:{year}-01-01,to_publication_date:{year}-12-31"
        data = self._request("/works", params=params)
        if not data:
            return None
        results = data.get("results") or []
        target = normalize_title(title)
        best_match: Tuple[float, Optional[dict]] = (0.0, None)
        for item in results:
            candidate = normalize_title(item.get("display_name", ""))
            if not candidate:
                continue
            score = SequenceMatcher(None, target, candidate).ratio()
            if score > best_match[0]:
                best_match = (score, item)
        threshold = 0.78 if year else 0.82
        if best_match[0] >= threshold:
            return best_match[1]
        return None


def normalize_doi(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    doi = raw.strip().lower()
    doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
    if doi.startswith("doi:"):
        doi = doi[4:]
    doi = doi.strip()
    return doi or None


def normalize_arxiv(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    arxiv = raw.strip()
    arxiv = arxiv.replace("arxiv:", "").replace("ArXiv:", "")
    arxiv = arxiv.strip()
    return arxiv or None


def normalize_title(title: str) -> str:
    lowered = title.lower()
    lowered = re.sub(r"[{}\"']", " ", lowered)
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    return lowered.strip()


def resolve_entry(entry: BibEntry, client: OpenAlexClient) -> Tuple[Optional[dict], str]:
    doi = entry.get("doi") or entry.get("doi")
    if not doi and entry.get("url"):
        url = entry.get("url", "")
        if "doi.org" in url:
            doi = url.split("doi.org", 1)[-1].lstrip("/")
    if doi:
        record = client.lookup_by_doi(doi)
        if record:
            return record, "doi"

    arxiv_id = entry.get("eprint") or entry.get("arxivid")
    if not arxiv_id and entry.get("url", "").lower().startswith("https://arxiv.org"):
        arxiv_id = entry.get("url").rsplit("/", 1)[-1]
    if arxiv_id:
        record = client.lookup_by_arxiv(arxiv_id)
        if record:
            return record, "arxiv"

    title = entry.get("title")
    year_field = entry.get("year")
    year = None
    if year_field and year_field.isdigit():
        try:
            year = int(year_field)
        except ValueError:
            year = None
    if title:
        record = client.search_by_title(title, year=year)
        if record:
            return record, "title"

    return None, ""


def write_output(
    mappings: List[dict],
    output_path: Optional[Path],
    fmt: str,
) -> None:
    if not output_path:
        print(json.dumps(mappings, indent=2, ensure_ascii=False))
        return

    if fmt == "json":
        output_path.write_text(json.dumps(mappings, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "bibkey",
                    "openalex_id",
                    "matched_by",
                    "display_name",
                    "doi",
                    "arxiv_id",
                    "source",
                ],
            )
            writer.writeheader()
            for row in mappings:
                writer.writerow(row)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Map BibTeX references to OpenAlex identifiers."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a BibTeX file or a .zip containing BibTeX files.",
    )
    parser.add_argument(
        "--output",
        help="Optional path to write the mapping (JSON or CSV). Defaults to stdout JSON.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "csv"),
        default="json",
        help="Serialization format when writing to --output (default: json).",
    )
    parser.add_argument(
        "--mailto",
        help="Contact email passed to OpenAlex for polite rate limiting.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay (seconds) between API requests (default: 0.5).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Retries for transient OpenAlex errors (default: 3).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="HTTP timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    input_path = Path(args.input).expanduser()
    output_path = Path(args.output).expanduser() if args.output else None

    try:
        entries = load_bib_entries(input_path)
    except Exception as exc:
        logging.error("Failed to load entries from %s: %s", input_path, exc)
        return 1

    client = OpenAlexClient(
        mailto=args.mailto,
        delay=args.delay,
        max_retries=args.max_retries,
        timeout=args.timeout,
    )

    mappings: List[dict] = []
    unresolved: List[BibEntry] = []

    for entry in entries:
        try:
            record, matched_by = resolve_entry(entry, client)
        except Exception as exc:
            logging.error("Lookup failed for %s (%s): %s", entry.key, entry.source, exc)
            unresolved.append(entry)
            continue

        if record:
            mappings.append(
                {
                    "bibkey": entry.key,
                    "openalex_id": record.get("id"),
                    "matched_by": matched_by,
                    "display_name": record.get("display_name"),
                    "doi": (record.get("ids") or {}).get("doi"),
                    "arxiv_id": (record.get("ids") or {}).get("arxiv"),
                    "source": entry.source,
                }
            )
            logging.info(
                "Resolved %s -> %s via %s",
                entry.key,
                record.get("id"),
                matched_by or "unknown",
            )
        else:
            unresolved.append(entry)
            logging.warning("No match for %s (%s)", entry.key, entry.get("title"))

    write_output(mappings, output_path, fmt=args.format)

    if unresolved:
        logging.warning("Unresolved entries (%d): %s", len(unresolved), ", ".join(e.key for e in unresolved))

    return 0 if not unresolved else 2


if __name__ == "__main__":
    sys.exit(main())

