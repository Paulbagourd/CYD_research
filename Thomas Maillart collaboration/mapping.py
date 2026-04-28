#!/usr/bin/env python3
"""
Map extracted keywords to the closest OpenAlex concept labels using KeyBERT
embeddings (SentenceTransformer backend) and cosine similarity.

The script reads:
  * `keywords_from_works.txt` for the comma-separated keyword list, or
  * every `*.txt` file within a directory (e.g. keywords_from_quantum_book/)
  * all `edges_*_norm.csv` files under `normalised_graphs/` for available concepts

For every keyword it finds the concept with the highest cosine similarity and
writes a CSV report with the keyword, the matched concept, and the similarity
score.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import List, Sequence, Set, Tuple

import numpy as np

try:
    from keybert import KeyBERT
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit(
        "KeyBERT is required. Install it with `pip install keybert sentence-transformers`."
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Map keywords from keywords_from_works.txt to the closest concept "
            "labels (source column) found in normalised_graphs/edges_*_norm.csv "
            "files using KeyBERT embeddings and cosine similarity."
        )
    )
    parser.add_argument(
        "--keywords",
        type=Path,
        default=None,
        help="Path to a comma-separated keyword list (default: keywords_from_works.txt)",
    )
    parser.add_argument(
        "--keyword-dir",
        type=Path,
        default=None,
        help="Directory containing multiple keyword *.txt files to process",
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
        default=Path("keyword_concept_mapping.csv"),
        help="Path to write the mapping CSV (default: keyword_concept_mapping.csv)",
    )
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="KeyBERT embedding model name or path (default: all-MiniLM-L6-v2)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size to use when embedding keywords (default: 256)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.8,
        help="Similarity threshold for secondary filtered outputs (default: 0.8)",
    )
    return parser.parse_args()


def read_keywords(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Keyword file not found: {path}")
    raw = path.read_text(encoding="utf-8")
    normalized = raw.replace("\n", ",")
    parts = [p.strip() for p in normalized.split(",") if p.strip()]
    return parts


def read_concepts(graph_dir: Path) -> List[str]:
    if not graph_dir.exists() or not graph_dir.is_dir():
        raise FileNotFoundError(f"Graph directory not found: {graph_dir}")
    concepts: Set[str] = set()
    for csv_path in sorted(graph_dir.glob("edges_*_norm.csv")):
        with csv_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if "source" not in reader.fieldnames:
                raise ValueError(f"'source' column missing in {csv_path}")
            for row in reader:
                concept = row["source"].strip()
                if concept:
                    concepts.add(concept)
    if not concepts:
        raise ValueError(
            f"No concepts found under {graph_dir} (files edges_*_norm.csv were empty?)"
        )
    return sorted(concepts)


def write_output(path: Path, mappings: Sequence[Tuple[str, str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["keyword", "concept", "similarity"])
        for keyword, concept, score in mappings:
            writer.writerow([keyword, concept, f"{score:.6f}"])


def write_wide_output(
    path: Path,
    file_results: Sequence[Tuple[str, Sequence[Tuple[str, str, float]]]],
) -> None:
    if not file_results:
        raise ValueError("No keyword mappings provided for wide export.")
    path.parent.mkdir(parents=True, exist_ok=True)
    header: List[str] = []
    max_rows = 0
    for label, mappings in file_results:
        header.extend([label, "concept", "score"])
        max_rows = max(max_rows, len(mappings))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row_idx in range(max_rows):
            row: List[str] = []
            for _, mappings in file_results:
                if row_idx < len(mappings):
                    keyword, concept, score = mappings[row_idx]
                    row.extend([keyword, concept, f"{score:.6f}"])
                else:
                    row.extend(["", "", ""])
            writer.writerow(row)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def preprocess_for_embedding(text: str) -> str:
    lowered = text.lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", lowered).strip()


def embed_texts(backend, texts: Sequence[str], batch_size: int) -> np.ndarray:
    embeddings: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        if not chunk:
            continue
        vectors = backend.embed(chunk)
        embeddings.append(np.asarray(vectors, dtype=np.float32))
    if not embeddings:
        return np.zeros((0, getattr(backend, "embedding_size", 0)), dtype=np.float32)
    return np.vstack(embeddings)


def derive_label(path: Path) -> str:
    stem = path.stem
    match = re.search(r"(abstract|chapter)_([0-9]+)", stem, re.IGNORECASE)
    if match:
        prefix = match.group(1).lower()
        index = match.group(2)
        return f"{prefix}_{index}"
    return stem


def sort_key_for_file(path: Path) -> Tuple[int, int, str]:
    stem = path.stem
    match = re.search(r"(abstract|chapter)_([0-9]+)", stem, re.IGNORECASE)
    if match:
        prefix = match.group(1).lower()
        index = int(match.group(2))
        prefix_rank = 0 if prefix == "abstract" else 1
        return (prefix_rank, index, stem)
    return (2, 0, stem)


def filter_mappings(
    mappings: Sequence[Tuple[str, str, float]], threshold: float
) -> List[Tuple[str, str, float]]:
    if threshold <= 0.0:
        return list(mappings)
    return [entry for entry in mappings if entry[2] >= threshold]


def find_best_matches(
    raw_keywords: Sequence[str],
    concepts: Sequence[str],
    backend,
    concept_matrix: np.ndarray,
    batch_size: int,
) -> List[Tuple[str, str, float]]:
    if not raw_keywords:
        return []
    keyword_texts = [preprocess_for_embedding(keyword) for keyword in raw_keywords]
    embeddings = embed_texts(backend, keyword_texts, batch_size=batch_size)
    if embeddings.shape[0] != len(raw_keywords):
        raise RuntimeError("Failed to embed keywords; unexpected embedding count.")
    embeddings = normalize_rows(embeddings)
    scores = embeddings @ concept_matrix.T
    best_indices = np.argmax(scores, axis=1)
    results: List[Tuple[str, str, float]] = []
    for raw_keyword, score_row, best_idx in zip(raw_keywords, scores, best_indices):
        best_idx_int = int(best_idx)
        best_score = float(score_row[best_idx_int])
        results.append((raw_keyword, concepts[best_idx_int], round(best_score, 6)))
    return results


def main() -> None:
    args = parse_args()

    if args.keywords is None and args.keyword_dir is None:
        args.keywords = Path("keywords_from_works.txt")

    concepts = read_concepts(args.graph_dir)
    concept_texts = [preprocess_for_embedding(concept) for concept in concepts]
    model = KeyBERT(model=args.embedding_model)
    backend = model.model

    concept_embeddings = embed_texts(backend, concept_texts, batch_size=args.batch_size)
    if concept_embeddings.shape[0] != len(concepts):
        raise RuntimeError("Failed to embed concepts; unexpected embedding count.")

    concept_matrix = normalize_rows(concept_embeddings)

    if args.keyword_dir:
        keyword_dir = args.keyword_dir
        if not keyword_dir.exists() or not keyword_dir.is_dir():
            raise FileNotFoundError(f"Keyword directory not found: {keyword_dir}")
        keyword_files = sorted(keyword_dir.glob("*.txt"), key=sort_key_for_file)
        if not keyword_files:
            raise ValueError(f"No *.txt keyword files found in {keyword_dir}")
        file_results: List[Tuple[str, List[Tuple[str, str, float]]]] = []
        total_mappings = 0
        for file_path in keyword_files:
            keywords = read_keywords(file_path)
            matches = find_best_matches(
                keywords, concepts, backend, concept_matrix, batch_size=args.batch_size
            )
            file_results.append((derive_label(file_path), matches))
            total_mappings += len(matches)
        write_wide_output(args.output, file_results)
        print(
            f"Wrote {total_mappings} keyword-to-concept mappings across "
            f"{len(file_results)} files to {args.output}"
        )
        thresholded_results = [
            (label, filter_mappings(mappings, args.threshold))
            for label, mappings in file_results
        ]
        threshold_total = sum(len(mappings) for _, mappings in thresholded_results)
        threshold_path = args.output.with_name(
            f"{args.output.stem}_thresholded{args.output.suffix}"
        )
        write_wide_output(threshold_path, thresholded_results)
        print(
            f"Wrote {threshold_total} keyword-to-concept mappings at or above "
            f"{args.threshold} across {len(thresholded_results)} files to {threshold_path}"
        )
        return
    else:
        if args.keywords is None:
            raise ValueError("No keyword input provided.")
        keywords = read_keywords(args.keywords)
        if not keywords:
            raise ValueError(f"No keywords found in {args.keywords}")
        mappings = find_best_matches(
            keywords, concepts, backend, concept_matrix, batch_size=args.batch_size
        )
        write_output(args.output, mappings)
        print(f"Wrote {len(mappings)} keyword-to-concept mappings to {args.output}")
        thresholded = filter_mappings(mappings, args.threshold)
        threshold_path = args.output.with_name(
            f"{args.output.stem}_thresholded{args.output.suffix}"
        )
        write_output(threshold_path, thresholded)
        print(
            f"Wrote {len(thresholded)} keyword-to-concept mappings at or above "
            f"{args.threshold} to {threshold_path}"
        )


if __name__ == "__main__":
    main()
