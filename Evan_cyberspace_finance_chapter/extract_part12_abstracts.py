#!/usr/bin/env python3
# Part I/II chapter extractor — abstracts and bodies
# Requirements: pip install pymupdf

import sys
import pathlib
import traceback
import csv
import re as rg
import fitz  # PyMuPDF


# Default to the provided PDF in this folder. Change if needed.
DEFAULT_PDF_NAME = "Quantum (2).pdf"


# Abstract detection patterns
ABSTRACT_LABELS = [r"Abstract", r"Summary", r"Résumé", r"Overview"]
ABSTRACT_LINE = rg.compile(
    r"^\s*(?P<label>" + r"|".join(ABSTRACT_LABELS) + r")\b[:.]?\s*(?P<rest>.*)$",
    rg.IGNORECASE | rg.MULTILINE,
)

SECTION_CANDIDATES: list[tuple[int, rg.Pattern[str]]] = [
    (0, rg.compile(r"^\s*(?:\d+(?:\.\d+)*)?\s*Introduction\b.*$", rg.IGNORECASE | rg.MULTILINE)),
    (1, rg.compile(r"^\s*\d+(?:\.\d+)*\s+[A-Z].*$", rg.MULTILINE)),
    (2, rg.compile(r"^\s*(Keywords?|Index terms?)\b.*$", rg.IGNORECASE | rg.MULTILINE)),
    (3, rg.compile(r"^\s*Section\b.*$", rg.IGNORECASE | rg.MULTILINE)),
]

ABOUT_SECTION_HDR = rg.compile(
    r"^\s*About the Author[s]?\b.*$", rg.IGNORECASE | rg.MULTILINE
)


def choose_pdf() -> pathlib.Path | None:
    here = pathlib.Path(__file__).resolve().parent
    if DEFAULT_PDF_NAME:
        p = (here / DEFAULT_PDF_NAME).resolve()
        if p.exists():
            return p
    pdfs = sorted(here.glob("*.pdf"))
    if len(pdfs) == 1:
        return pdfs[0]
    print(f"Found {len(pdfs)} PDFs in {here}.")
    try:
        import tkinter as tk
        from tkinter.filedialog import askopenfilename

        root = tk.Tk(); root.withdraw()
        p = askopenfilename(title="Select the PDF", filetypes=[("PDF files", "*.pdf")])
        return pathlib.Path(p) if p else None
    except Exception:
        print("Enter full path to the PDF: ", end="", flush=True)
        s = sys.stdin.readline().strip()
        return pathlib.Path(s) if s else None


def preview_toc(toc: list[tuple[int, str, int]], limit: int = 60) -> None:
    print("== ToC preview ==")
    for i, (lvl, title, page) in enumerate(toc[:limit]):
        print(f"{i:>3}  L{lvl}  p{page:<4}  {title}")
    if len(toc) > limit:
        print(f"... ({len(toc)-limit} more)")


def find_parts_in_toc(toc: list[tuple[int, str, int]]) -> dict[str, tuple[int, int]]:
    parts: dict[str, tuple[int, int]] = {}
    for i, (lvl, title, _page) in enumerate(toc):
        t = str(title)
        if "I" not in parts and rg.search(r"\bPart\s+I\b", t, rg.IGNORECASE):
            parts["I"] = (lvl, i)
        elif "II" not in parts and rg.search(r"\bPart\s+II\b", t, rg.IGNORECASE):
            parts["II"] = (lvl, i)
        elif "III" not in parts and rg.search(r"\bPart\s+III\b", t, rg.IGNORECASE):
            parts["III"] = (lvl, i)
    return parts


def gather_L2_under_part(
    toc: list[tuple[int, str, int]], part_level: int, part_idx: int
) -> list[dict[str, object]]:
    """Return all L2 entries (title/author lines) between this Part and the next L1/L0."""
    items: list[dict[str, object]] = []
    i = part_idx + 1
    while i < len(toc):
        lvl, title, page = toc[i]
        if lvl <= part_level:  # next Part or higher block
            break
        if lvl == part_level + 1:
            items.append({"title": str(title).strip(), "page": page, "level": lvl})
        i += 1
    return items


def pick_chapter_titles_from_L2(l2_items: list[dict[str, object]]) -> list[dict[str, object]]:
    """
    ToC alternates [title, authors]. Keep index 0,2,4,... as chapters.
    Skip entries that start with 'Summary'.
    """
    chapters: list[dict[str, object]] = []
    for idx, it in enumerate(l2_items):
        if idx % 2 != 0:
            continue  # likely an author line
        t = str(it["title"]) if isinstance(it.get("title"), str) else str(it.get("title", ""))
        if rg.match(r"^\s*Summary\b", t, rg.IGNORECASE):
            continue
        chapters.append({"title": t, "page": int(it["page"]), "level": int(it["level"])})
    return chapters


def build_page_ranges(chapters: list[dict[str, object]], end_page_of_part: int) -> list[dict[str, object]]:
    chapters = sorted(chapters, key=lambda x: int(x["page"]))
    for j in range(len(chapters)):
        start = int(chapters[j]["page"])
        stop = int(chapters[j + 1]["page"]) if j + 1 < len(chapters) else end_page_of_part + 1
        chapters[j]["start_page"] = start
        chapters[j]["end_page_excl"] = max(start + 1, stop)
    return chapters


def find_part_end_page(
    toc: list[tuple[int, str, int]], part_level: int, part_idx: int, doc_page_count: int
) -> int:
    i = part_idx + 1
    while i < len(toc):
        lvl, _title, page = toc[i]
        if lvl <= part_level:
            return max(1, page - 1)
        i += 1
    return doc_page_count


def read_pages(doc: fitz.Document, start_page: int, end_page_excl: int) -> str:
    texts: list[str] = []
    for pno in range(start_page - 1, end_page_excl - 1):
        texts.append(doc[pno].get_text("text"))
    return "\n\n".join(texts)


def find_section_start(text: str, start_pos: int = 0) -> int | None:
    candidates: list[tuple[int, int]] = []
    for priority, pattern in SECTION_CANDIDATES:
        m = pattern.search(text, start_pos)
        if m is None:
            continue
        candidates.append((priority, m.start()))
    if not candidates:
        return None
    priority, position = min(candidates, key=lambda x: (x[0], x[1]))
    return position


def strip_about_section(body: str) -> str:
    m = ABOUT_SECTION_HDR.search(body)
    if not m:
        return body.strip()
    return body[: m.start()].rstrip()


def extract_abstract_and_body(text: str) -> tuple[str, str]:
    text = text.replace("\r\n", "\n")
    m = ABSTRACT_LINE.search(text)
    abstract = ""
    body = ""

    if m:
        inline = (m.group("rest") or "").strip()
        start = m.end()
        section_start = find_section_start(text, start)
        end = section_start if section_start is not None else len(text)
        abstract_block = text[start:end].strip()
        abstract = (inline + ("\n\n" + abstract_block if abstract_block else "")).strip()
        body_start = section_start if section_start is not None else end
        body = text[body_start:].strip()
    else:
        section_start = find_section_start(text)
        if section_start is not None:
            abstract = text[:section_start].strip()
            body = text[section_start:].strip()
        else:
            abstract = text.strip()
            body = ""

    abstract = rg.sub(r"\s+\n", "\n", abstract).strip()
    body = strip_about_section(rg.sub(r"\s+\n", "\n", body))
    return abstract, body


def main() -> None:
    try:
        target_chapter = 19
        if len(sys.argv) > 1:
            try:
                target_chapter = int(sys.argv[1])
            except ValueError:
                print(f"Invalid chapter number: {sys.argv[1]!r}"); return

        pdf_path = choose_pdf()
        if not pdf_path or not pdf_path.exists():
            print("No valid PDF selected/found. Aborting."); return

        print(f"Reading PDF: {pdf_path}")
        doc = fitz.open(pdf_path)
        toc = doc.get_toc(simple=True)
        if not toc:
            print("No ToC in this PDF."); return

        preview_toc(toc, limit=60)

        parts = find_parts_in_toc(toc)
        if not parts:
            print("Could not find 'Part I' / 'Part II' in the ToC."); return

        rows: list[dict[str, object]] = []
        global_chapter_number = 0
        for label in ("I", "II", "III"):
            if label not in parts:
                continue
            part_level, part_idx = parts[label]
            end_page_of_part = find_part_end_page(toc, part_level, part_idx, doc.page_count)
            l2_items = gather_L2_under_part(toc, part_level, part_idx)
            chapters = pick_chapter_titles_from_L2(l2_items)
            if not chapters:
                print(f"No chapter candidates under Part {label}."); continue
            chapters = build_page_ranges(chapters, end_page_of_part)

            for k, ch in enumerate(chapters, start=1):
                global_chapter_number += 1
                if global_chapter_number != target_chapter:
                    continue
                text = read_pages(doc, int(ch["start_page"]), int(ch["end_page_excl"]))
                abstract, body = extract_abstract_and_body(text)
                rows.append(
                    {
                        "part": f"Part {label}",
                        "chapter_number": k,
                        "global_chapter_number": global_chapter_number,
                        "chapter_title": str(ch["title"]),
                        "abstract": abstract,
                        "body": body,
                    }
                )

        doc.close()

        if not rows:
            print(f"Chapter {target_chapter} not found in Part I/II."); return

        out_csv = pdf_path.with_name(f"{pdf_path.stem}_part12.csv")
        abstracts_dir = pdf_path.with_name("abstracts")
        chapters_dir = pdf_path.with_name("chapters")
        abstracts_dir.mkdir(exist_ok=True)
        chapters_dir.mkdir(exist_ok=True)

        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["part", "chapter_number", "global_chapter_number", "chapter_title", "abstract", "body"],
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
                suffix = f"{int(row['global_chapter_number']):02d}"
                abstract_path = abstracts_dir / f"abstract_{suffix}.txt"
                with abstract_path.open("w", encoding="utf-8") as abstract_file:
                    abstract_text = row["abstract"] or ""
                    abstract_file.write(abstract_text)
                chapter_path = chapters_dir / f"chapter_{suffix}.txt"
                with chapter_path.open("w", encoding="utf-8") as chapter_file:
                    chapter_text = row["body"] or ""
                    chapter_file.write(chapter_text)
        print(f"Saved chapter {target_chapter}: {out_csv} (rows={len(rows)})")

    except Exception:
        print("Error during extraction:\n", traceback.format_exc())


if __name__ == "__main__":
    main()


