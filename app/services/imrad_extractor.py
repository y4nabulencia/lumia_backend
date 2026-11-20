"""
imrad_extractor.py
──────────────────
Lightweight, single-pass, structure-first IMRAD & subheading extractor using PyMuPDF.

Design goals:
  1. Zero heavy AI models (no DistilBERT, no NLI zero-shot, no Ollama, no EasyOCR).
  2. Uses the PDF's own Table of Contents (or embedded outline) as a ground-truth
     blueprint when available, and falls back seamlessly to typography + geometry
     profiling (100%-bold lines, font size, alignment, left-margin check, table-bbox
     exclusion) for PDFs without a TOC.
  3. Reuses the already-loaded local `multi-qa-MiniLM-L6-cos-v1` embedding model
     ONLY as a lightweight semantic tie-breaker for unfamiliar chapter titles.
  4. Strictly non-overlapping section boundaries:
       - Introduction keeps ALL of its own subheadings and stops at RRL or Methods.
       - Results and Discussion never duplicate the same pages.
       - Stops cleanly at Appendices / Back-matter so embedded user manuals or
         rubrics are never misread as main thesis chapters.
  5. Emits explicit `[[SUBHEADING:...]]` markers so `imrad_structure_service.py`
     renders every real subheading directly without regex guesswork.
"""

from __future__ import annotations

import base64
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import pymupdf as fitz

from app.services.logging_service import log

# ─────────────────────────────────────────────────────────────────────────────
# Configuration & Canonical Chapter Patterns
# ─────────────────────────────────────────────────────────────────────────────

MAX_SECTION_CHARS: int = 80_000
MIN_SECTION_CHARS: int = 80
PREVIEW_PAGES_PER_SECTION: int = 3

# Ordered IMRAD + structural chapter classification rules.
# Each entry maps a canonical bucket -> list of regex patterns (matched against
# cleaned, uppercased chapter titles).
CHAPTER_PATTERNS: Dict[str, List[str]] = {
    "introduction": [
        r"^(?:CHAPTER\s+(?:I|1|ONE)\s*[:\-\.]?\s*)?INTRODUCTION$",
        r"^(?:CHAPTER\s+(?:I|1|ONE)\s*[:\-\.]?\s*)?(?:THE\s+)?PROBLEM\s+AND\s+ITS\s+(?:BACKGROUND|SETTING)$",
        r"^(?:I\.|1\.)\s*INTRODUCTION$",
        r"^INTRODUCTION\s+AND\s+BACKGROUND$",
    ],
    "rrl": [
        r"^(?:CHAPTER\s+(?:II|2|TWO)\s*[:\-\.]?\s*)?REVIEW\s+OF\s+RELATED\s+LITERATURE(?:\s+AND\s+STUDIES)?$",
        r"^(?:CHAPTER\s+(?:II|2|TWO)\s*[:\-\.]?\s*)?RELATED\s+(?:LITERATURE|STUDIES|WORKS?)(?:\s+AND\s+(?:LITERATURE|STUDIES|WORKS?))?$",
        r"^(?:II\.|2\.)\s*REVIEW\s+OF\s+RELATED\s+LITERATURE.*$",
        r"^LITERATURE\s+REVIEW$",
    ],
    "methods": [
        r"^(?:CHAPTER\s+(?:III|3|THREE|II|2|TWO)\s*[:\-\.]?\s*)?(?:RESEARCH\s+)?METHODOLOGY$",
        r"^(?:CHAPTER\s+(?:III|3|THREE|II|2|TWO)\s*[:\-\.]?\s*)?(?:MATERIALS\s+AND\s+)?METHODS(?:\s+AND\s+PROCEDURES)?$",
        r"^(?:CHAPTER\s+(?:III|3|THREE|II|2|TWO)\s*[:\-\.]?\s*)?RESEARCH\s+(?:DESIGN\s+AND\s+)?METHODOLOGY$",
        r"^(?:III\.|3\.|II\.|2\.)\s*(?:RESEARCH\s+)?METHOD(?:OLOGY|S).*$",
        r"^METHODOLOGY\s+AND\s+DESIGN$",
    ],
    "results": [
        r"^(?:CHAPTER\s+(?:IV|4|FOUR|III|3|THREE)\s*[:\-\.]?\s*)?RESULTS?\s+AND\s+DISCUSSIONS?$",
        r"^(?:CHAPTER\s+(?:IV|4|FOUR|III|3|THREE)\s*[:\-\.]?\s*)?RESULTS?(?:\s+AND\s+FINDINGS)?$",
        r"^(?:CHAPTER\s+(?:IV|4|FOUR)\s*[:\-\.]?\s*)?PRESENTATION,?\s*ANALYSIS,?\s*AND\s+INTERPRETATION\s+OF\s+DATA$",
        r"^(?:CHAPTER\s+(?:IV|4|FOUR)\s*[:\-\.]?\s*)?PRESENTATION\s+AND\s+ANALYSIS\s+OF\s+DATA$",
        r"^(?:CHAPTER\s+(?:IV|4|FOUR)\s*[:\-\.]?\s*)?DATA\s+(?:PRESENTATION|ANALYSIS\s+AND\s+INTERPRETATION)$",
        r"^(?:IV\.|4\.)\s*RESULTS?(?:\s+AND\s+DISCUSSIONS?)?$",
        r"^FINDINGS\s+AND\s+DISCUSSIONS?$",
    ],
    "discussion": [
        r"^(?:CHAPTER\s+(?:V|5|FIVE)\s*[:\-\.]?\s*)?SUMMARY,?\s*CONCLUSIONS?,?\s*AND\s+RECOMMENDATIONS?$",
        r"^(?:CHAPTER\s+(?:V|5|FIVE)\s*[:\-\.]?\s*)?SUMMARY,?\s*FINDINGS,?\s*CONCLUSIONS?,?\s*AND\s+RECOMMENDATIONS?$",
        r"^(?:CHAPTER\s+(?:V|5|FIVE)\s*[:\-\.]?\s*)?CONCLUSIONS?\s+AND\s+RECOMMENDATIONS?$",
        r"^(?:CHAPTER\s+(?:V|5|FIVE)\s*[:\-\.]?\s*)?SUMMARY\s+AND\s+CONCLUSIONS?$",
        r"^(?:CHAPTER\s+(?:V|5|FIVE)\s*[:\-\.]?\s*)?DISCUSSIONS?(?:\s+AND\s+CONCLUSIONS?)?$",
        r"^(?:V\.|5\.)\s*(?:SUMMARY,?\s*)?CONCLUSIONS?(?:\s+AND\s+RECOMMENDATIONS?)?$",
        r"^CONCLUSIONS?$",
        r"^IMPLICATIONS\s+AND\s+RECOMMENDATIONS?$",
    ],
    "references": [
        r"^REFERENCES?(?:\s+CITED)?$",
        r"^BIBLIOGRAPHY$",
        r"^LITERATURE\s+CITED$",
        r"^WORKS?\s+CITED$",
    ],
    "back_matter": [
        r"^APPENDI(?:X|CES)$",
        r"^ANNEX(?:ES)?$",
        r"^CURRICULUM\s+VITAE$",
        r"^ABOUT\s+THE\s+AUTHORS?$",
    ],
}

# Semantic prototypes for optional MiniLM tie-breaking when a chapter heading
# doesn't match any explicit regex above.
_CHAPTER_PROTOTYPES: Dict[str, str] = {
    "introduction": "Introduction, background of the study, statement of the problem",
    "rrl":          "Review of related literature and related studies",
    "methods":      "Research methodology, materials and methods, research design and procedures",
    "results":      "Results and discussion, presentation, analysis and interpretation of data",
    "discussion":   "Summary, conclusions, implications and recommendations",
    "references":   "References, bibliography, literature cited",
    "back_matter":  "Appendices, annexes, curriculum vitae, supplementary documents",
}
_PROTOTYPE_VECS: Optional[Dict[str, Any]] = None

FRONT_MATTER_HEADINGS: Set[str] = {
    "BIOGRAPHICAL DATA", "BIOGRAPHY", "ACKNOWLEDGMENT", "ACKNOWLEDGMENTS",
    "ABSTRACT", "DEDICATION", "APPROVAL SHEET", "TABLE OF CONTENTS",
    "LIST OF TABLES", "LIST OF FIGURES", "LIST OF APPENDICES",
    "LIST OF APPENDIX TABLES", "LIST OF APPENDIX FIGURES", "TITLE PAGE",
}

CAPTION_RE = re.compile(r"^(Table|Figure|Fig\.?)\s+\d+(?:[\.\:\-\,]\s*.*|$)", re.IGNORECASE)
TRUE_CAPTION_RE = re.compile(r"^(Table|Figure|Fig\.?)\s+\d+[\.\:\-\,]")
NUMBERING_PREFIX_RE = re.compile(r"^(?:(?:\d+(?:\.\d+)*|[IVXLC]+|[A-Z])[\.\)]\s+)")
REFERENCE_ENTRY_RE = re.compile(
    r"^(?:\[\d+\]|\d+\.\s|[A-ZÀ-Ö][a-zà-ö\-]+,\s+[A-Z]\.|[A-ZÀ-Ö][a-zà-ö\-]+,\s+[A-Z][a-z]+)"
)


# ─────────────────────────────────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LineInfo:
    text: str
    page_num: int          # 1-based PDF page number
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    all_bold: bool         # True ONLY if every non-whitespace span is bold
    any_bold: bool
    is_italic: bool
    is_centered: bool
    is_upper: bool
    in_table: bool = False


@dataclass
class TocEntry:
    title: str
    printed_page: Optional[int]   # Arabic page number from TOC (None if roman numeral)
    is_major: bool                # ALL CAPS or top-level in outline
    indent: float = 0.0
    bucket: Optional[str] = None


@dataclass
class ChapterSpan:
    bucket: str                   # introduction | rrl | methods | results | discussion | references | back_matter
    title: str
    start_page: int               # 1-based PDF page
    start_y: float                # Y coordinate of heading on start_page
    end_page: int                 # Inclusive 1-based PDF page
    end_y: Optional[float] = None # Y coordinate cut on end_page (if next chapter starts on same page)
    toc_subheadings: List[str] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Chapter Classifier (Deterministic First, MiniLM Tie-Breaker)
# ─────────────────────────────────────────────────────────────────────────────

def _clean_title(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"[\.\:\-\s]+$", "", t).strip()
    return t


def classify_chapter_heading(text: str, allow_semantic: bool = True) -> Optional[str]:
    cleaned = _clean_title(text).upper()
    if not cleaned or len(cleaned) < 4 or len(cleaned) > 95:
        return None
    if cleaned in FRONT_MATTER_HEADINGS:
        return None

    # 1. Exact / regex deterministic match
    for bucket, patterns in CHAPTER_PATTERNS.items():
        for pat in patterns:
            if re.match(pat, cleaned, re.IGNORECASE):
                return bucket

    # 2. Lightweight semantic tie-breaker using already-loaded local MiniLM
    if allow_semantic and len(cleaned.split()) <= 10:
        try:
            import numpy as np
            from app.services.embedding_service import embedding_service

            global _PROTOTYPE_VECS
            if _PROTOTYPE_VECS is None:
                _PROTOTYPE_VECS = {
                    k: np.array(embedding_service.get_embedding(v), dtype=np.float32)
                    for k, v in _CHAPTER_PROTOTYPES.items()
                }

            vec = np.array(embedding_service.get_embedding(cleaned.title()), dtype=np.float32)
            best_bucket, best_sim = None, 0.0
            for bucket, pvec in _PROTOTYPE_VECS.items():
                sim = float(np.dot(vec, pvec))
                if sim > best_sim:
                    best_sim = sim
                    best_bucket = bucket
            if best_sim >= 0.72:
                return best_bucket
        except Exception:
            pass

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Single-Pass PDF Line Extraction & Typography Profiling
# ─────────────────────────────────────────────────────────────────────────────

def _extract_page_lines(page: fitz.Page, page_num: int, table_rects: Optional[List[fitz.Rect]] = None) -> List[LineInfo]:
    """
    Extracts visual lines from a PDF page and merges horizontally split spans
    that sit on the same baseline (e.g., Word justified text where PyMuPDF
    splits words into separate line objects at the same y0).
    """
    pw = page.rect.width
    table_rects = table_rects or []
    raw_items: List[Dict[str, Any]] = []
    page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            non_empty = [s for s in spans if s.get("text", "").strip()]
            if not non_empty:
                continue

            raw_text = "".join(s.get("text", "") for s in spans)
            text = re.sub(r"\s+", " ", raw_text).strip()
            if not text:
                continue

            x0, y0, x1, y1 = line["bbox"]
            avg_size = round(sum(s["size"] for s in non_empty) / len(non_empty), 1)
            span_bolds = [
                ("Bold" in s.get("font", "") or bool(s.get("flags", 0) & 16))
                for s in non_empty
            ]
            all_bold = all(span_bolds)
            any_bold = any(span_bolds)
            is_italic = all(
                ("Italic" in s.get("font", "") or "Oblique" in s.get("font", "") or bool(s.get("flags", 0) & 2))
                for s in non_empty
            )

            mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            in_table = any(
                (tr.x0 - 4 <= mx <= tr.x1 + 4) and (tr.y0 - 4 <= my <= tr.y1 + 4)
                for tr in table_rects
            )

            raw_items.append({
                "text": text,
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "size": avg_size,
                "all_bold": all_bold,
                "any_bold": any_bold,
                "is_italic": is_italic,
                "in_table": in_table,
            })

    # Sort top-to-bottom, then left-to-right
    raw_items.sort(key=lambda it: (round(it["y0"], 1), round(it["x0"], 1)))

    # Merge same-baseline fragments (fixes Word justified lines split into separate words)
    merged: List[Dict[str, Any]] = []
    for it in raw_items:
        if (
            merged
            and not it["in_table"]
            and not merged[-1]["in_table"]
            and abs(it["y0"] - merged[-1]["y0"]) <= 2.5
            and it["x0"] >= merged[-1]["x1"] - 4.0
        ):
            prev = merged[-1]
            prev["text"] = f"{prev['text']} {it['text']}"
            prev["x1"] = max(prev["x1"], it["x1"])
            prev["y0"] = min(prev["y0"], it["y0"])
            prev["y1"] = max(prev["y1"], it["y1"])
            prev["all_bold"] = prev["all_bold"] and it["all_bold"]
            prev["any_bold"] = prev["any_bold"] or it["any_bold"]
            prev["is_italic"] = prev["is_italic"] and it["is_italic"]
        else:
            merged.append(it)

    lines: List[LineInfo] = []
    for it in merged:
        text = it["text"]
        x0, y0, x1, y1 = it["x0"], it["y0"], it["x1"], it["y1"]
        cx = (x0 + x1) / 2.0
        is_centered = abs(cx - pw / 2.0) < 42.0 and (x1 - x0) < (pw * 0.78)
        alpha_chars = [c for c in text if c.isalpha()]
        is_upper = bool(alpha_chars) and all(c.isupper() for c in alpha_chars)

        lines.append(LineInfo(
            text=text,
            page_num=page_num,
            x0=x0, y0=y0, x1=x1, y1=y1,
            size=it["size"],
            all_bold=it["all_bold"],
            any_bold=it["any_bold"],
            is_italic=it["is_italic"],
            is_centered=is_centered,
            is_upper=is_upper,
            in_table=it["in_table"],
        ))

    return lines


def _profile_document(pages_lines: Dict[int, List[LineInfo]], page_heights: Dict[int, float]) -> Dict[str, Any]:
    """
    Computes:
      - body_size: most frequent non-bold font size
      - body_x0:   most frequent left margin of body lines
      - running_headers / running_footers: text repeated at top/bottom across >= 3 pages
    """
    size_counter: Counter = Counter()
    x0_counter: Counter = Counter()
    top_text_pages: Dict[str, Set[int]] = {}
    bot_text_pages: Dict[str, Set[int]] = {}

    for pg, lines in pages_lines.items():
        ph = page_heights.get(pg, 792.0)
        for ln in lines:
            if not ln.all_bold and not ln.in_table and len(ln.text) > 35:
                size_counter[ln.size] += len(ln.text)
                x0_counter[round(ln.x0 / 4.0) * 4.0] += 1

            norm = re.sub(r"\d+", "#", ln.text.strip().lower())
            if ln.y1 < 68.0:
                top_text_pages.setdefault(norm, set()).add(pg)
            elif ln.y0 > ph - 68.0:
                bot_text_pages.setdefault(norm, set()).add(pg)

    body_size = size_counter.most_common(1)[0][0] if size_counter else 11.0
    body_x0 = x0_counter.most_common(1)[0][0] if x0_counter else 72.0

    # Find the leftmost common margin (paragraph first lines are indented +36pt)
    if x0_counter:
        common_x0s = [x for x, cnt in x0_counter.most_common(4) if cnt >= 5]
        if common_x0s:
            body_x0 = min(common_x0s)

    repeating_headers = {t for t, pgs in top_text_pages.items() if len(pgs) >= 3}
    repeating_footers = {t for t, pgs in bot_text_pages.items() if len(pgs) >= 3}

    return {
        "body_size": body_size,
        "body_x0": body_x0,
        "repeating_headers": repeating_headers,
        "repeating_footers": repeating_footers,
    }


def _is_header_or_footer(ln: LineInfo, page_height: float, profile: Dict[str, Any]) -> bool:
    txt = ln.text.strip()
    # Standalone page number (Arabic or Roman) near top or bottom margin
    if (ln.y1 < 75.0 or ln.y0 > page_height - 75.0):
        if re.fullmatch(r"(?:page\s*)?(?:\d{1,4}|[ivxIVX]{1,6})", txt, re.IGNORECASE):
            return True
    norm = re.sub(r"\d+", "#", txt.lower())
    if ln.y1 < 68.0 and norm in profile["repeating_headers"]:
        return True
    if ln.y0 > page_height - 68.0 and norm in profile["repeating_footers"]:
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Table of Contents (TOC) Blueprint Parser
# ─────────────────────────────────────────────────────────────────────────────

_TOC_LINE_RE = re.compile(
    r"^(?P<title>.+?)\s*(?:\.{2,}|\s{2,})\s*(?P<page>\d{1,4}|[ivxIVX]{1,6})\s*$"
)


def _parse_toc_blueprint(doc: fitz.Document, pages_lines: Dict[int, List[LineInfo]]) -> Tuple[List[TocEntry], Set[int]]:
    """
    Extracts the thesis's Table of Contents blueprint from either:
      1. Embedded PDF outline (`doc.get_toc()`), or
      2. Printed `TABLE OF CONTENTS` pages in the first 25 pages of the PDF.

    Returns (entries, toc_page_numbers).
    """
    toc_pages: Set[int] = set()
    entries: List[TocEntry] = []

    # 1. Scan first 25 pages for the FIRST "TABLE OF CONTENTS" heading
    max_scan = min(25, len(doc))
    toc_start_pg: Optional[int] = None
    for pg in range(1, max_scan + 1):
        for ln in pages_lines.get(pg, []):
            if re.fullmatch(r"TABLE\s+OF\s+CONTENTS", ln.text.strip(), re.IGNORECASE):
                toc_start_pg = pg
                break
        if toc_start_pg:
            break

    if toc_start_pg:
        for pg in range(toc_start_pg, min(toc_start_pg + 6, len(doc) + 1)):
            page_entries: List[TocEntry] = []
            hit_other_list = False
            for ln in pages_lines.get(pg, []):
                txt = ln.text.strip()
                if pg > toc_start_pg and re.match(
                    r"^(?:LIST\s+OF\s+(?:TABLES|FIGURES|APPENDICES|APPENDIX)|ABSTRACT|INTRODUCTION|CHAPTER\s+I)\b",
                    txt, re.IGNORECASE
                ) and not _TOC_LINE_RE.match(txt):
                    hit_other_list = True
                    break

                m = _TOC_LINE_RE.match(txt)
                if m:
                    raw_title = _clean_title(m.group("title"))
                    raw_pg = m.group("page").strip()
                    if not raw_title or len(raw_title) < 2:
                        continue
                    printed_pg = int(raw_pg) if raw_pg.isdigit() else None
                    alpha = [c for c in raw_title if c.isalpha()]
                    is_upper = bool(alpha) and all(c.isupper() for c in alpha)
                    bucket = classify_chapter_heading(raw_title, allow_semantic=False)
                    is_major = is_upper or (bucket is not None)
                    page_entries.append(TocEntry(
                        title=raw_title,
                        printed_page=printed_pg,
                        is_major=is_major,
                        indent=ln.x0,
                        bucket=bucket,
                    ))

            if page_entries:
                toc_pages.add(pg)
                entries.extend(page_entries)
            if hit_other_list or (pg > toc_start_pg and not page_entries):
                break

    # 2. Fallback to embedded PDF bookmarks if no printed TOC was found
    if not entries:
        pdf_toc = doc.get_toc()
        if pdf_toc:
            for level, title, pg_num in pdf_toc:
                clean = _clean_title(title)
                if not clean:
                    continue
                bucket = classify_chapter_heading(clean, allow_semantic=False)
                entries.append(TocEntry(
                    title=clean,
                    printed_page=pg_num if isinstance(pg_num, int) and pg_num > 0 else None,
                    is_major=(level == 1) or (bucket is not None),
                    indent=float(level),
                    bucket=bucket,
                ))

    # Also mark LIST OF TABLES / FIGURES / APPENDICES pages right after TOC as skip pages
    if toc_pages:
        last_toc = max(toc_pages)
        for pg in range(last_toc + 1, min(last_toc + 10, len(doc) + 1)):
            top_lines = [ln.text.strip().upper() for ln in pages_lines.get(pg, [])[:6]]
            if any(
                re.match(r"^LIST\s+OF\s+(?:TABLES|FIGURES|APPENDICES|APPENDIX)", t)
                for t in top_lines
            ):
                toc_pages.add(pg)
            else:
                # Could be a continuation page of a List of Appendices (has dot-leaders)
                dot_lines = sum(1 for ln in pages_lines.get(pg, []) if _TOC_LINE_RE.match(ln.text.strip()))
                if dot_lines >= 3:
                    toc_pages.add(pg)
                else:
                    break

    return entries, toc_pages


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Resolve Exact Non-Overlapping Chapter Spans
# ─────────────────────────────────────────────────────────────────────────────

def _is_major_heading_line(ln: LineInfo, profile: Dict[str, Any]) -> bool:
    if ln.in_table:
        return False
    txt = ln.text.strip()
    if len(txt) < 4 or len(txt) > 95:
        return False
    if _TOC_LINE_RE.match(txt):
        return False
    if CAPTION_RE.match(txt):
        return False
    # Major headings are bold, ALL CAPS, or noticeably larger than body font
    return ln.all_bold or ln.is_upper or (ln.size >= profile["body_size"] + 1.0)


def _locate_chapters(
    total_pages: int,
    pages_lines: Dict[int, List[LineInfo]],
    page_heights: Dict[int, float],
    profile: Dict[str, Any],
    toc_entries: List[TocEntry],
    toc_pages: Set[int],
) -> List[ChapterSpan]:
    """
    Finds the exact (page, y0) start of each main chapter in document order.
    Guarantees strict monotonic order and stops at `back_matter` (Appendices).
    """
    first_body_pg = (max(toc_pages) + 1) if toc_pages else 1

    # Group TOC subheadings under their parent TOC chapter bucket
    toc_subheadings_by_bucket: Dict[str, List[str]] = {}
    toc_chapter_printed_pages: Dict[str, int] = {}
    current_toc_bucket: Optional[str] = None
    for entry in toc_entries:
        if entry.is_major:
            b = entry.bucket or classify_chapter_heading(entry.title, allow_semantic=True)
            current_toc_bucket = b
            if b and entry.printed_page is not None and b not in toc_chapter_printed_pages:
                toc_chapter_printed_pages[b] = entry.printed_page
        elif current_toc_bucket and entry.printed_page is not None:
            toc_subheadings_by_bucket.setdefault(current_toc_bucket, []).append(entry.title)

    # Scan all candidate major headings starting after front-matter/TOC
    found: List[Tuple[str, str, int, float]] = []  # (bucket, title, pg, y0)
    seen_buckets: Set[str] = set()

    # Expected order to prevent late false-positives from jumping backwards
    BUCKET_RANK = {
        "introduction": 1,
        "rrl":          2,
        "methods":      3,
        "results":      4,
        "discussion":   5,
        "references":   6,
        "back_matter":  7,
    }
    max_rank_seen = 0

    for pg in range(first_body_pg, total_pages + 1):
        if pg in toc_pages:
            continue
        ph = page_heights.get(pg, 792.0)
        for ln in pages_lines.get(pg, []):
            if _is_header_or_footer(ln, ph, profile):
                continue
            if not _is_major_heading_line(ln, profile):
                continue

            # For body scan, require ALL CAPS or centered or larger font for chapter-level matches
            # (prevents a left-aligned Title Case subheading like "Methodology" inside a table/list
            # from overriding a real chapter heading)
            is_chapter_styled = (ln.is_upper and ln.all_bold) or (ln.is_centered and ln.all_bold) or (ln.size >= profile["body_size"] + 1.5)
            if not is_chapter_styled:
                continue

            bucket = classify_chapter_heading(ln.text, allow_semantic=(ln.is_centered and ln.is_upper))
            if not bucket:
                continue

            rank = BUCKET_RANK[bucket]
            # Stop immediately once we hit APPENDICES / back_matter (after at least 1 IMRAD chapter)
            if bucket == "back_matter":
                if found:
                    found.append((bucket, _clean_title(ln.text), pg, ln.y0))
                    break
                continue

            # Skip if already found this bucket or out of order
            if bucket in seen_buckets:
                continue
            if rank < max_rank_seen:
                continue

            seen_buckets.add(bucket)
            max_rank_seen = rank
            found.append((bucket, _clean_title(ln.text), pg, ln.y0))

        if found and found[-1][0] == "back_matter":
            break

    if not found:
        return []

    # Build strict, non-overlapping ChapterSpans
    spans: List[ChapterSpan] = []
    for i, (bucket, title, start_pg, start_y) in enumerate(found):
        if bucket == "back_matter":
            break
        if i + 1 < len(found):
            next_pg, next_y = found[i + 1][2], found[i + 1][3]
            if next_pg == start_pg:
                end_pg = start_pg
                end_y = next_y
            else:
                end_pg = next_pg - 1
                end_y = None
        else:
            end_pg = total_pages
            end_y = None

        spans.append(ChapterSpan(
            bucket=bucket,
            title=title,
            start_page=start_pg,
            start_y=start_y,
            end_page=end_pg,
            end_y=end_y,
            toc_subheadings=toc_subheadings_by_bucket.get(bucket, []),
        ))

    return spans


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Typographic + TOC Subheading Detection & Clean Section Extraction
# ─────────────────────────────────────────────────────────────────────────────

def _norm_label(s: str) -> str:
    s = NUMBERING_PREFIX_RE.sub("", s.strip())
    s = re.sub(r"[^a-z0-9\s]", "", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _is_subheading_line(
    ln: LineInfo,
    prev_ln: Optional[LineInfo],
    next_ln: Optional[LineInfo],
    profile: Dict[str, Any],
    toc_sub_norms: Set[str],
    chapter_title_norm: str,
) -> bool:
    """
    Determines whether a line is a real subheading inside a section.
    Combines TOC blueprint confirmation with strict typographic signals.
    """
    if ln.in_table:
        return False

    txt = ln.text.strip()
    if not txt or len(txt) < 3 or len(txt) > 100:
        return False

    norm = _norm_label(txt)
    if not norm or norm == chapter_title_norm:
        return False
    if CAPTION_RE.match(txt) or _TOC_LINE_RE.match(txt):
        return False

    # 1. Ground-truth TOC match (requires bold or larger font or isolated line)
    if norm in toc_sub_norms:
        if ln.all_bold or ln.any_bold or ln.size > profile["body_size"]:
            return True

    # 2. Strict typographic subheading rules (works even without a TOC!)
    words = txt.split()
    if len(words) < 1 or len(words) > 12:
        return False

    # Must be 100% bold OR noticeably larger than body font
    is_styled = ln.all_bold or (ln.size >= profile["body_size"] + 1.0)
    if not is_styled:
        return False

    # Subheadings do not end with sentence punctuation (. : ? ;)
    if re.search(r"[\.\:\?\;\,]$", txt):
        return False

    # Reject pure numbers, percentages, or numeric-heavy lines
    if sum(c.isdigit() for c in txt) / max(len(txt), 1) > 0.30:
        return False

    # Reject lines ending in dangling articles/prepositions (wrapped sentence fragment)
    if re.search(r"\b(?:and|or|the|in|of|to|for|with|by|a|an|that|which|is|are|was|were)\s*$", txt, re.IGNORECASE):
        return False

    # Must start with uppercase or numbering
    if not (txt[0].isupper() or txt[0].isdigit()):
        return False

    # Reject ALL-CAPS single words that are likely diagram/table labels (e.g. "INPUT", "TOTAL")
    if len(words) == 1 and ln.is_upper:
        return False

    # Reject table-like indented labels: must be near left body margin OR centered
    body_x0 = profile["body_x0"]
    near_left_margin = abs(ln.x0 - body_x0) <= 45.0
    if not (near_left_margin or ln.is_centered):
        return False

    # Check vertical isolation OR Title Case ratio
    gap_above = (ln.y0 - prev_ln.y1) if prev_ln else 30.0
    gap_below = (next_ln.y0 - ln.y1) if next_ln else 30.0
    has_gap = gap_above >= 14.0 or gap_below >= 10.0

    # Title-case check for multi-word lines (ignore small stop words)
    small_words = {"of", "the", "and", "in", "to", "for", "on", "at", "by", "a", "an", "or", "with", "be"}
    sig_words = [w for w in words if w.lower() not in small_words and len(w) > 1]
    tc_ratio = (sum(1 for w in sig_words if w[0].isupper()) / len(sig_words)) if sig_words else 1.0

    if tc_ratio >= 0.70 and (has_gap or ln.all_bold):
        return True
    if NUMBERING_PREFIX_RE.match(txt) and tc_ratio >= 0.50:
        return True

    return False


def _extract_media_zones(
    page: fitz.Page,
    page_num: int,
    lines: List[LineInfo],
    table_rects: List[fitz.Rect],
    result_media: Dict[str, str],
) -> List[Dict[str, Any]]:
    """
    Captures crisp table/figure image snippets using PyMuPDF's detected table bboxes
    and embedded image bboxes, returning exclusion zones with their markers.
    """
    zones: List[Dict[str, Any]] = []
    page_rect = page.rect
    img_rects = [fitz.Rect(im["bbox"]) for im in page.get_image_info() if im.get("bbox")]

    # Find caption lines on this page
    caption_lines = [ln for ln in lines if TRUE_CAPTION_RE.match(ln.text.strip()) and not ln.in_table]

    used_table_idx: Set[int] = set()
    used_img_idx: Set[int] = set()

    for cap in caption_lines:
        is_table = cap.text.strip().upper().startswith("TABLE")
        clip_rect: Optional[fitz.Rect] = None

        if is_table:
            # Match closest table below caption
            best_idx, best_dist = None, 220.0
            for idx, tr in enumerate(table_rects):
                if idx in used_table_idx:
                    continue
                dist = tr.y0 - cap.y0
                if -20.0 <= dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                used_table_idx.add(best_idx)
                tr = table_rects[best_idx]
                clip_rect = fitz.Rect(
                    max(0.0, min(cap.x0, tr.x0) - 10),
                    max(0.0, min(cap.y0, tr.y0) - 6),
                    min(page_rect.width, max(cap.x1, tr.x1) + 10),
                    min(page_rect.height, tr.y1 + 8),
                )
        else:
            # Figure caption is usually below or above an embedded image
            best_idx, best_dist = None, 500.0
            for idx, ir in enumerate(img_rects):
                if idx in used_img_idx:
                    continue
                if (ir.width * ir.height) < 2500:
                    continue  # skip tiny icons
                dist = min(abs(cap.y0 - ir.y1), abs(ir.y0 - cap.y1))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                used_img_idx.add(best_idx)
                ir = img_rects[best_idx]
                clip_rect = fitz.Rect(
                    max(0.0, min(cap.x0, ir.x0) - 10),
                    max(0.0, min(cap.y0, ir.y0) - 6),
                    min(page_rect.width, max(cap.x1, ir.x1) + 10),
                    min(page_rect.height, max(cap.y1, ir.y1) + 8),
                )
            else:
                # Vector-diagram fallback (e.g., Word Shapes / IPO boxes / flowcharts / arrows)
                try:
                    draw_rects: List[fitz.Rect] = []
                    for d in page.get_drawings():
                        r = d.get("rect")
                        if not r:
                            continue
                        dr = fitz.Rect(r)
                        # Ignore full-page frames and microscopic specks
                        if dr.width > page_rect.width * 0.92 and dr.height > page_rect.height * 0.92:
                            continue
                        if dr.width < 8 and dr.height < 8:
                            continue
                        # Must sit above the figure caption (within 680pt)
                        if dr.y1 <= cap.y0 + 10 and (cap.y0 - dr.y0) < 680:
                            draw_rects.append(dr)

                    if draw_rects:
                        u = fitz.Rect(draw_rects[0])
                        for dr in draw_rects[1:]:
                            u |= dr

                        if u.width >= 100 and u.height >= 60:
                            top_y = u.y0
                            # Include short floating diagram labels right above the boxes
                            # (e.g. "INPUT   PROCESS   OUTPUT") without swallowing subheadings
                            for ln in lines:
                                if (u.y0 - 38.0) <= ln.y1 <= (u.y0 + 6.0):
                                    txt_l = ln.text.strip()
                                    if ln.is_upper and len(txt_l) <= 45:
                                        top_y = min(top_y, ln.y0)

                            clip_rect = fitz.Rect(
                                max(0.0, min(cap.x0, u.x0) - 14),
                                max(0.0, top_y - 8),
                                min(page_rect.width, max(cap.x1, u.x1) + 14),
                                min(page_rect.height, max(cap.y1, u.y1) + 8),
                            )
                except Exception as vec_err:
                    log.warn(f"Vector diagram clip check failed on page {page_num}: {vec_err}")

        if clip_rect is None or clip_rect.height < 35 or clip_rect.width < 50:
            continue

        try:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip_rect, alpha=False)
            b64_img = base64.b64encode(pix.tobytes("jpeg", jpg_quality=80)).decode("utf-8")
            prefix = "T" if is_table else "F"
            mid = f"{prefix}_{page_num}_{len(result_media)}"
            result_media[mid] = f"data:image/jpeg;base64,{b64_img}"
            tag = "TABLE" if is_table else "FIGURE"
            marker = f"[[{tag}_IMAGE:{mid}]]"
            zones.append({
                "y0": clip_rect.y0,
                "y1": clip_rect.y1,
                "marker": marker,
                "caption": cap.text.strip(),
            })
        except Exception as e:
            log.warn(f"Media clip failed on page {page_num}: {e}")

    return zones


def _postprocess_references(lines: List[str]) -> str:
    entries: List[str] = []
    current: List[str] = []
    for line in lines:
        s = line.strip()
        if not s or re.fullmatch(r"\d+", s):
            continue
        if REFERENCE_ENTRY_RE.match(s) and current:
            joined = " ".join(current)
            if len(joined) > 20:
                entries.append(joined)
            current = [s]
        else:
            current.append(s)
    if current:
        joined = " ".join(current)
        if len(joined) > 20:
            entries.append(joined)
    if not entries:
        return "\n\n".join(lines).strip()
    return "\n\n".join(entries)


def _join_paragraph_lines(raw_lines: List[str]) -> str:
    """Reflow wrapped PDF lines into clean prose while fixing hyphen breaks."""
    out = ""
    for part in raw_lines:
        s = part.strip()
        if not s:
            continue
        if not out:
            out = s
        elif out.endswith("-") and not out.endswith(" -") and s[0].islower():
            out = out[:-1] + s
        else:
            out += " " + s
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Public Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def extract_imrad_from_pdf(
    pdf_path: str,
    title: str = "",
    authors: str = "",
) -> Dict[str, Any]:
    """
    Single-pass structured IMRAD extraction directly from a PDF file.

    Returns the exact dictionary contract expected by `ocr_service.py` and `papers.py`:
      - sections:           {section_key: structured_text_with_markers}
      - section_pages:      {section_key: preview_page_nums}
      - full_section_pages: {section_key: all_page_nums}
      - imrad_pages:        sorted unique preview page numbers
      - media:              {media_id: data_uri_jpeg}
      - detected_subheadings: [ordered unique subheading titles]
      - geometry_lines:     {section_key: set_of_subheading_titles}
    """
    doc = fitz.open(pdf_path)
    total_pages = len(doc)

    pages_lines: Dict[int, List[LineInfo]] = {}
    pages_tables: Dict[int, List[fitz.Rect]] = {}
    page_heights: Dict[int, float] = {}

    # ── 1. Fast single-pass text/typography extraction (NO find_tables yet) ──
    for idx in range(total_pages):
        pg_num = idx + 1
        page = doc.load_page(idx)
        page_heights[pg_num] = page.rect.height
        pages_lines[pg_num] = _extract_page_lines(page, pg_num, table_rects=None)

    profile = _profile_document(pages_lines, page_heights)
    toc_entries, toc_pages = _parse_toc_blueprint(doc, pages_lines)

    log.info(
        "Structure profile ready",
        pages=total_pages,
        body_size=profile["body_size"],
        body_x0=round(profile["body_x0"], 1),
        toc_entries=len(toc_entries),
        toc_pages=str(sorted(toc_pages)),
    )

    # ── 2. Locate exact non-overlapping chapter boundaries ───────────────────
    chapters = _locate_chapters(
        total_pages=total_pages,
        pages_lines=pages_lines,
        page_heights=page_heights,
        profile=profile,
        toc_entries=toc_entries,
        toc_pages=toc_pages,
    )

    if not chapters:
        doc.close()
        log.warn("Structure extractor found no IMRAD chapters")
        return {
            "sections": {},
            "section_pages": {},
            "full_section_pages": {},
            "imrad_pages": [],
            "media": {},
            "detected_subheadings": [],
            "geometry_lines": {},
        }

    log.info(
        "Chapter spans resolved",
        spans=str({c.bucket: f"p.{c.start_page}-{c.end_page}" for c in chapters}),
    )

    # ── 2b. Run find_tables() ONLY on the resolved IMRAD pages (5-10x faster) ─
    IMRAD_EXPORT_BUCKETS = {"introduction", "methods", "results", "discussion", "references"}
    for chap in chapters:
        if chap.bucket not in IMRAD_EXPORT_BUCKETS or chap.bucket == "references":
            continue
        for pg in range(chap.start_page, chap.end_page + 1):
            if pg in pages_tables:
                continue
            page = doc.load_page(pg - 1)
            try:
                t_finder = page.find_tables()
                t_rects = [fitz.Rect(t.bbox) for t in t_finder.tables]
            except Exception:
                t_rects = []
            pages_tables[pg] = t_rects
            if t_rects:
                # Re-extract with table_rects so table cells are cleanly tagged & not merged across columns
                pages_lines[pg] = _extract_page_lines(page, pg, table_rects=t_rects)

    result_sections: Dict[str, str] = {}
    result_pages: Dict[str, List[int]] = {}
    result_media: Dict[str, str] = {}
    detected_subheadings: List[str] = []
    geometry_lines: Dict[str, Set[str]] = {}

    for chap in chapters:
        if chap.bucket not in IMRAD_EXPORT_BUCKETS:
            continue

        sec_key = chap.bucket
        sec_pages = list(range(chap.start_page, chap.end_page + 1))
        toc_sub_norms = {_norm_label(s) for s in chap.toc_subheadings}
        chap_title_norm = _norm_label(chap.title)

        sec_blocks: List[str] = []
        para_buf: List[str] = []
        ref_lines: List[str] = []
        sec_subs: List[str] = []

        def flush_para() -> None:
            if para_buf:
                joined = _join_paragraph_lines(para_buf)
                if joined:
                    sec_blocks.append(joined)
                para_buf.clear()

        for pg in sec_pages:
            page = doc.load_page(pg - 1)
            ph = page_heights[pg]
            raw_lines = pages_lines.get(pg, [])

            # Filter lines to this chapter's vertical slice on start/end pages
            page_lines: List[LineInfo] = []
            for ln in raw_lines:
                if _is_header_or_footer(ln, ph, profile):
                    continue
                if pg == chap.start_page and ln.y0 <= chap.start_y + 2.0:
                    continue  # Skip cover/title text above the chapter heading & heading itself
                if pg == chap.end_page and chap.end_y is not None and ln.y0 >= chap.end_y - 2.0:
                    continue
                page_lines.append(ln)

            if sec_key == "references":
                for ln in page_lines:
                    ref_lines.append(ln.text)
                continue

            # Extract media zones (tables & figures) on this page
            media_zones = _extract_media_zones(
                page, pg, page_lines, pages_tables.get(pg, []), result_media
            )
            emitted_zones: Set[int] = set()

            for idx_l, ln in enumerate(page_lines):
                prev_ln = page_lines[idx_l - 1] if idx_l > 0 else None
                next_ln = page_lines[idx_l + 1] if idx_l + 1 < len(page_lines) else None

                # Check if line falls inside a captured table/figure image zone
                y_mid = (ln.y0 + ln.y1) / 2.0
                zone_hit = None
                for z_idx, z in enumerate(media_zones):
                    if z["y0"] - 2.0 <= y_mid <= z["y1"] + 2.0:
                        zone_hit = (z_idx, z)
                        break

                if zone_hit is not None:
                    z_idx, z = zone_hit
                    if z_idx not in emitted_zones:
                        flush_para()
                        sec_blocks.append(z["caption"])
                        sec_blocks.append(z["marker"])
                        emitted_zones.add(z_idx)
                    continue

                # Skip raw table cell text even if no caption triggered an image clip
                if ln.in_table:
                    continue

                # Check for subheading
                if _is_subheading_line(ln, prev_ln, next_ln, profile, toc_sub_norms, chap_title_norm):
                    flush_para()
                    clean_sub = ln.text.strip()
                    sec_blocks.append(f"[[SUBHEADING:{clean_sub}]]")
                    if clean_sub not in sec_subs:
                        sec_subs.append(clean_sub)
                    if clean_sub not in detected_subheadings:
                        detected_subheadings.append(clean_sub)
                    continue

                # Check for paragraph break (first-line indent or vertical gap > 1.5x line height)
                line_h = max(ln.y1 - ln.y0, 10.0)
                gap_above = (ln.y0 - prev_ln.y1) if prev_ln else 0.0
                is_bullet = bool(re.match(r"^(?:[\-\*•▪◦]|\d+[\.\)]|[a-z][\.\)])\s+", ln.text))
                is_indented = (ln.x0 - profile["body_x0"]) >= 18.0

                if para_buf and (is_bullet or is_indented or gap_above >= line_h * 1.35):
                    flush_para()

                para_buf.append(ln.text)

            # Flush any remaining media zones not hit by text lines
            for z_idx, z in enumerate(media_zones):
                if z_idx not in emitted_zones:
                    flush_para()
                    sec_blocks.append(z["caption"])
                    sec_blocks.append(z["marker"])
                    emitted_zones.add(z_idx)

        flush_para()

        if sec_key == "references":
            final_text = _postprocess_references(ref_lines)
        else:
            final_text = "\n\n".join(sec_blocks).strip()

        if len(final_text) >= MIN_SECTION_CHARS:
            result_sections[sec_key] = final_text[:MAX_SECTION_CHARS]
            result_pages[sec_key] = sec_pages
            if sec_subs:
                geometry_lines[sec_key] = set(sec_subs)
            log.info(
                f"Section '{sec_key}' extracted cleanly",
                pages=f"{sec_pages[0]}-{sec_pages[-1]}",
                subheadings=len(sec_subs),
                chars=len(result_sections[sec_key]),
            )

    doc.close()

    preview_sec_pages = {k: v[:PREVIEW_PAGES_PER_SECTION] for k, v in result_pages.items()}
    preview_pages = sorted({pg for pgs in preview_sec_pages.values() for pg in pgs})

    return {
        "sections":             result_sections,
        "section_pages":        preview_sec_pages,
        "full_section_pages":   result_pages,
        "imrad_pages":          preview_pages,
        "media":                result_media,
        "detected_subheadings": detected_subheadings,
        "geometry_lines":       geometry_lines,
    }
