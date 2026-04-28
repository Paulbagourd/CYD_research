#!/usr/bin/env python3
# Keyword extraction for quantum book abstracts and chapters
# Requirements: pip install keybert sentence-transformers

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterable

from keybert import KeyBERT


DEFAULT_MODEL = "sentence-transformers/allenai-specter"
DEFAULT_TOP_N = 20
DEFAULT_RANGE = (2, 3)
DEFAULT_NR_CANDIDATES = 80
DEFAULT_DIVERSITY = 0.7
DEFAULT_STOP_WORDS = "english"
DEFAULT_STRICT_LITERAL = True
DEFAULT_JACCARD_THRESHOLD = 0.5


def discover_sources(root: Path, folders: Iterable[str]) -> list[tuple[str, Path]]:
    sources: list[tuple[str, Path]] = []
    for folder in folders:
        base = (root / folder).resolve()
        if not base.exists():
            continue
        for path in sorted(base.glob("*.txt")):
            sources.append((folder, path))
    return sources

def build_output_name(folder: str, source: Path) -> str:
    match = re.search(r"(abstract|chapter)_(\d+)", source.stem, re.IGNORECASE)
    if match:
        return f"keywords_from_{match.group(1).lower()}_{match.group(2)}.txt"
    return f"keywords_from_{folder.lower()}_{source.stem}.txt"


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s*\n+\s*", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def token_set(phrase: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9]+", phrase.lower()))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    union = len(a | b)
    return inter / union if union else 0.0


def extract_keywords(
    kw_model: KeyBERT,
    raw_text: str,
    top_n: int,
    ngram_range: tuple[int, int],
    stop_words: str | None,
    nr_candidates: int,
    diversity: float,
    strict_literal: bool,
    jaccard_threshold: float,
) -> list[tuple[str, float]]:
    cleaned = clean_text(raw_text)
    if not cleaned:
        return []

    candidates = kw_model.extract_keywords(
        cleaned,
        keyphrase_ngram_range=ngram_range,
        nr_candidates=nr_candidates,
        top_n=nr_candidates,
        stop_words=stop_words,
        use_maxsum=False,
        use_mmr=True,
        diversity=diversity,
    )

    if strict_literal:
        text_lc = cleaned.lower()
        candidates = [(k, s) for (k, s) in candidates if k.lower() in text_lc]

    kept: list[tuple[str, float]] = []
    seen_sets: list[set[str]] = []
    for phrase, score in candidates:
        tokens = token_set(phrase)
        if not tokens:
            continue
        if any(jaccard(tokens, existing) > jaccard_threshold for existing in seen_sets):
            continue
        kept.append((phrase, float(score)))
        seen_sets.append(tokens)
        if len(kept) >= top_n:
            break

    return kept


def extract_numeric_suffix(path: Path) -> int | None:
    match = re.search(r"(?:abstract|chapter)_(\d+)", path.stem, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def write_summary_csv(
    results: dict[str, dict[int, list[tuple[str, float]]]],
    out_dir: Path,
    max_keywords: int,
) -> None:
    abstracts = results.get("abstracts", {})
    chapters = results.get("chapters", {})
    indices = sorted(set(abstracts) | set(chapters))
    if not indices:
        return

    header: list[str] = []
    for idx in indices:
        header.extend(
            [
                f"abstract_{idx}",
                f"abstract_{idx}_score",
                f"chapter_{idx}",
                f"chapter_{idx}_score",
            ]
        )

    csv_path = out_dir / "keywords_summary.csv"
    row_count = max_keywords
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for rank in range(row_count):
            row: list[str | float] = []
            for idx in indices:
                abs_entries = abstracts.get(idx, [])
                if rank < len(abs_entries):
                    abs_kw, abs_score = abs_entries[rank]
                else:
                    abs_kw, abs_score = "", ""
                chap_entries = chapters.get(idx, [])
                if rank < len(chap_entries):
                    chap_kw, chap_score = chap_entries[rank]
                else:
                    chap_kw, chap_score = "", ""
                row.extend([abs_kw, abs_score, chap_kw, chap_score])
            writer.writerow(row)

    print(f"Wrote {csv_path} ({len(header)} columns, {row_count} rows).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract keywords from abstracts/chapters using KeyBERT."
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help=f"Number of keywords per document (default: {DEFAULT_TOP_N}).",
    )
    parser.add_argument(
        "--ngram-min",
        type=int,
        default=DEFAULT_RANGE[0],
        help=f"Minimum n-gram size (default: {DEFAULT_RANGE[0]}).",
    )
    parser.add_argument(
        "--ngram-max",
        type=int,
        default=DEFAULT_RANGE[1],
        help=f"Maximum n-gram size (default: {DEFAULT_RANGE[1]}).",
    )
    parser.add_argument(
        "--nr-candidates",
        type=int,
        default=DEFAULT_NR_CANDIDATES,
        help=f"Number of candidate phrases considered before filtering (default: {DEFAULT_NR_CANDIDATES}).",
    )
    parser.add_argument(
        "--diversity",
        type=float,
        default=DEFAULT_DIVERSITY,
        help=f"MMR diversity parameter (default: {DEFAULT_DIVERSITY}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"HuggingFace sentence-transformers model (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--strict-literal",
        dest="strict_literal",
        action="store_true",
        default=DEFAULT_STRICT_LITERAL,
        help="Require keywords to appear literally in the cleaned text (default: enabled).",
    )
    parser.add_argument(
        "--no-strict-literal",
        dest="strict_literal",
        action="store_false",
        help="Disable literal phrase filtering.",
    )
    parser.add_argument(
        "--jaccard-threshold",
        type=float,
        default=DEFAULT_JACCARD_THRESHOLD,
        help=f"Maximum Jaccard similarity allowed between kept phrases (default: {DEFAULT_JACCARD_THRESHOLD}).",
    )
    parser.add_argument(
        "--folders",
        nargs="*",
        default=["abstracts", "chapters"],
        help="Subfolders to scan for .txt files (default: abstracts chapters).",
    )
    parser.add_argument(
        "--output-folder",
        type=str,
        default="keywords_from_quantum_book",
        help="Destination folder for keyword files (default: keywords_from_quantum_book).",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    sources = discover_sources(root, args.folders)
    if not sources:
        print("No source .txt files found. Check the abstracts/chapters folders.")
        return

    out_dir = (root / args.output_folder).resolve()
    out_dir.mkdir(exist_ok=True)

    kw_model = KeyBERT(model=args.model)
    ngram_range = (min(args.ngram_min, args.ngram_max), max(args.ngram_min, args.ngram_max))

    results: dict[str, dict[int, list[tuple[str, float]]]] = {}

    for folder, path in sources:
        text = path.read_text(encoding="utf-8", errors="ignore")
        keyword_entries = extract_keywords(
            kw_model=kw_model,
            raw_text=text,
            top_n=args.top_n,
            ngram_range=ngram_range,
            stop_words=DEFAULT_STOP_WORDS,
            nr_candidates=args.nr_candidates,
            diversity=args.diversity,
            strict_literal=args.strict_literal,
            jaccard_threshold=args.jaccard_threshold,
        )

        folder_key = folder.lower()
        doc_index = extract_numeric_suffix(path)
        if doc_index is not None:
            results.setdefault(folder_key, {})[doc_index] = keyword_entries

        keywords = [kw for kw, _score in keyword_entries]
        out_name = build_output_name(folder, path)
        out_path = out_dir / out_name
        with out_path.open("w", encoding="utf-8") as fh:
            fh.write(", ".join(keywords))
        print(f"Wrote {out_path} ({len(keywords)} keywords).")

    write_summary_csv(results, out_dir, args.top_n)


if __name__ == "__main__":
    main()
