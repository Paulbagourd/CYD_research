"""
Aggregate OpenAlex mappings from chapter-level CSVs into consolidated outputs.

Usage:
    python build_openalex_map.py

The script scans `openalex_mappings/` for chapter raw CSVs beginning with `1_`
or `2_`, merges them into `map_bibtex_to_openalex_raw.csv`, and then derives the
two-column summary `map_bibtex_to_openalex.csv`.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List


RAW_DIR = Path("openalex_mappings")
RAW_OUTPUT = Path("map_bibtex_to_openalex_raw.csv")
SUMMARY_OUTPUT = Path("map_bibtex_to_openalex.csv")


def load_chapter_rows() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    fieldnames: List[str] | None = None

    for csv_path in sorted(RAW_DIR.glob("*_raw.csv")):
        if not csv_path.name.startswith(("1_", "2_")):
            continue

        with csv_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if fieldnames is None:
                fieldnames = reader.fieldnames or []
            for row in reader:
                bibkey = (row.get("bibkey") or "").strip()
                source = (row.get("source") or "").strip()
                if not bibkey and not source:
                    continue
                key = (source, bibkey)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                rows.append({name: row.get(name, "") for name in fieldnames})

    if not rows:
        return []

    # Ensure consistent columns by filling missing keys with empty strings.
    columns = list(rows[0].keys())
    normalised: List[Dict[str, str]] = []
    for row in rows:
        normalised.append({col: row.get(col, "") for col in columns})
    return normalised


def write_raw(rows: Iterable[Dict[str, str]]) -> None:
    rows = list(rows)
    if not rows:
        RAW_OUTPUT.write_text("", encoding="utf-8")
        return

    columns = list(rows[0].keys())
    with RAW_OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary(rows: Iterable[Dict[str, str]]) -> int:
    entries: List[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for row in rows:
        title = (row.get("display_name") or "").strip()
        openalex_id = (row.get("openalex_id") or "").strip()
        if not title or not openalex_id:
            continue
        key = (title, openalex_id)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        entries.append(key)

    with SUMMARY_OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["title", "openalex_id"])
        writer.writerows(entries)
    return len(entries)


def main() -> int:
    if not RAW_DIR.exists():
        raise SystemExit(f"Missing directory: {RAW_DIR}")

    rows = load_chapter_rows()
    write_raw(rows)
    count = write_summary(rows)
    print(f"Wrote {len(rows)} rows to {RAW_OUTPUT}")
    print(f"Wrote {count} entries to {SUMMARY_OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
