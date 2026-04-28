#!/usr/bin/env python3
"""
Map OpenAlex keyword strings to their closest concept labels using KeyBERT
embeddings (SentenceTransformer backend) and cosine similarity.

Inputs:
  * openalex_keywords_with_scores.csv (default) providing a `keyword` column
  * all concept labels from normalised_graphs/edges_*_norm.csv

Outputs:
  * mapping_keybert_keywords_to_alex_concepts.csv with columns:
      keyword, mapped concept, score
  * mapping_keybert_keywords_to_alex_concepts_thresholded.csv filtered by
    --threshold (default 0.0, i.e. no filtering)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from mapping import (  # reuse existing helpers
    embed_texts,
    filter_mappings,
    find_best_matches,
    normalize_rows,
    preprocess_for_embedding,
    read_concepts,
)

try:
    from keybert import KeyBERT
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit(
        "KeyBERT is required. Install it with `pip install keybert sentence-transformers`."
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Map keywords from openalex_keywords_with_scores.csv to the closest "
            "OpenAlex concept labels using KeyBERT embeddings."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("openalex_keywords_with_scores.csv"),
        help="CSV file containing a keyword column (default: openalex_keywords_with_scores.csv)",
    )
    parser.add_argument(
        "--keyword-column",
        default="keyword",
        help="Column name holding keywords in the input CSV (default: keyword)",
    )
    parser.add_argument(
        "--graph-dir",
        type=Path,
        default=Path("normalised_graphs"),
        help="Directory containing edges_*_norm.csv files (default: normalised_graphs)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("mapping_keybert_keywords_to_alex_concepts.csv"),
        help="Output CSV path (default: mapping_keybert_keywords_to_alex_concepts.csv)",
    )
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="KeyBERT embedding model name or path (default: all-MiniLM-L6-v2)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Batch size to use when embedding keywords (default: 512)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Similarity threshold for filtered output (default: 0.0, disabled)",
    )
    return parser.parse_args()


def read_keywords_from_csv(path: Path, column: str) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Keyword CSV not found: {path}")
    keywords: List[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if column not in reader.fieldnames:
            raise ValueError(
                f"Column '{column}' not found in {path}. Available columns: {reader.fieldnames}"
            )
        for row in reader:
            value = (row.get(column) or "").strip()
            if value:
                keywords.append(value)
    if not keywords:
        raise ValueError(f"No keywords found in column '{column}' of {path}")
    return keywords


def write_output(path: Path, mappings: Sequence[Tuple[str, str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["keyword", "mapped concept", "score"])
        for keyword, concept, score in mappings:
            writer.writerow([keyword, concept, f"{score:.6f}"])


def deduplicate_preserve_order(items: Sequence[str]) -> List[str]:
    seen = set()
    unique: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def main() -> None:
    args = parse_args()

    keywords = read_keywords_from_csv(args.input, args.keyword_column)
    keywords = deduplicate_preserve_order(keywords)
    concepts = read_concepts(args.graph_dir)

    concept_texts = [preprocess_for_embedding(concept) for concept in concepts]
    model = KeyBERT(model=args.embedding_model)
    backend = model.model

    concept_embeddings = embed_texts(backend, concept_texts, batch_size=args.batch_size)
    if concept_embeddings.shape[0] != len(concepts):
        raise RuntimeError("Failed to embed concepts; unexpected embedding count.")

    concept_matrix = normalize_rows(concept_embeddings)

    matches = find_best_matches(
        keywords, concepts, backend, concept_matrix, batch_size=args.batch_size
    )
    matches.sort(key=lambda entry: entry[2], reverse=True)

    write_output(args.output, matches)
    print(f"Wrote {len(matches)} keyword-to-concept mappings to {args.output}")

    thresholded = filter_mappings(matches, args.threshold)
    threshold_path = args.output.with_name(f"{args.output.stem}_thresholded{args.output.suffix}")
    write_output(threshold_path, thresholded)
    print(
        f"Wrote {len(thresholded)} keyword-to-concept mappings at or above "
        f"{args.threshold} to {threshold_path}"
    )


if __name__ == "__main__":
    main()
