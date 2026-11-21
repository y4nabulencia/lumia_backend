<div align="center">

# 🔬 LUMIA — Smart Research Retrieval, Archiving & Recommendation Engine

**Lightweight, 100% Local IMRAD Thesis Scanner & Multi-Vector Semantic Retrieval Backend**

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyMuPDF](https://img.shields.io/badge/PyMuPDF-Layout_Engine-064E3B?style=for-the-badge)
![Sentence--Transformers](https://img.shields.io/badge/MiniLM--L6-384d_Local-10B981?style=for-the-badge)
![Qdrant](https://img.shields.io/badge/Qdrant-Local_Vector_DB-DC2626?style=for-the-badge)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)

</div>

---

## 📖 Overview

**LUMIA Backend** is a 100% offline, CPU-friendly academic thesis ingestion and semantic retrieval engine built with **FastAPI**, **PyMuPDF**, **Sentence-Transformers (`multi-qa-MiniLM-L6-cos-v1`)**, **Qdrant**, and **SQLite**.

It parses compiled thesis PDFs into clean, non-overlapping **IMRAD** chapters (**Introduction, Methodology, Results, Discussion, and References**) along with all subheadings, tables, raster figures, and Word vector-shape diagrams—then indexes every section into **6 named 384-dimensional vectors** in Qdrant for section-targeted semantic search and recommendations.

---

## 🆕 Recent Overhaul & Fixes (v1.3 — Lightweight Structure-First Engine)

### What Changed
- **New Single-Pass Structure-First IMRAD Extractor** (`app/services/imrad_extractor.py`):
  - Profiles each PDF's baseline body font, margins, and repeating headers/footers in a single PyMuPDF pass (merging Word-justified split spans on the same baseline).
  - Parses the thesis **Table of Contents** (or embedded PDF bookmarks) as a structural blueprint and combines it with strict typography rules (`100% bold`, margin alignment, table-bbox exclusion) so it also works on PDFs without a TOC.
  - Added **vector-diagram capture** (`page.get_drawings()`) so Word Shapes / IPO box diagrams and flowcharts are screenshotted cleanly as `[[FIGURE_IMAGE:...]]` instead of leaking scrambled text.
  - Emits explicit `[[SUBHEADING:...]]` markers so `imrad_structure_service.py` renders exact subheadings without regex guesswork.
- **Retired Heavy / Redundant AI Dependencies**:
  - Removed blocking `Ollama (gemma2:2b)` HTTP calls, startup `EasyOCR` weight loading, `DistilBERT` 9-class, and `Zero-Shot NLI` from the active IMRAD pipeline.
  - Reuses the single local `models/multi-qa-MiniLM-L6-cos-v1` (~90 MB) for both semantic chapter tie-breaking and 6-vector Qdrant retrieval.
  - Archived retired training scripts, legacy migrations, defense logs, and scanned-PDF OCR docs cleanly into **[`for_fut_integ/`](for_fut_integ/INDEX.md)**.
- **Bug Fixes & Stability**:
  - **Fixed truncated Introduction**: Introduction now retains all of its own subheadings and stops cleanly at RRL or Methodology.
  - **Fixed Results/Discussion duplication**: Chapters are strictly non-overlapping and stop cleanly before `APPENDICES` (preventing embedded appendix user manuals from being misread).
  - **Fixed `500` on `confirm-upload` & `DELETE`**: Imported `ActivityLog` in `app/core/database.py` and auto-called `init_db()` on startup so `activity_logs` is always created.
  - **Fixed `Failed to Fetch` mid-upload**: Added `--reload-dir app` in `lumia.bat` so Uvicorn no longer restarts when `uploads/`, `thesis.db`, or `qdrant_storage/` are written.
  - **Added missing API endpoints**: `GET /api/v1/system/health` and `POST /api/v1/auth/logout`.
  - **Enriched Upload & Approval Attribution**: Included `approved_by` across Qdrant upsert, keyword search, browse mode, and semantic search payloads (`app/api/endpoints/papers.py`), syncing live `uploaded_by`, `uploader_role`, and `approved_by` directly from SQLite.
  - **Terminal Logging Overhaul**: Unified `[YYYY-MM-DD HH:MM:SS]` date + timestamps across all app channels (`logging_service.py`), task progress (`task_manager.py`), and Uvicorn HTTP/server logs (`log_config.json`).

### Verified Extraction Output (138-Page Undergraduate Thesis, CPU-Only)

| Section | Pages | Subheadings Extracted | Media Captured | Result |
|---|---|---|---|---|
| **Introduction** | `p. 16–26` | **7 / 7** (`Statement of the Problem`, `Objectives of the Study`, `Conceptual Framework`, `Significance of the Study`, `Time and Place of the Study`, `Scope and Limitation of the Study`, `Definition of Terms`) | 1 figure | Exact (stops before RRL) |
| **Methodology** | `p. 44–50` | **9 / 9** (`Research Design` → `Development Model`) | 6 tables/figures | Exact |
| **Results** | `p. 51–58` | **0** (0 table-header false positives) | 8 tables | Exact (no duplication) |
| **Discussion** | `p. 59–61` | **3 / 3** (`Summary`, `Conclusion`, `Recommendation`) | 0 | Exact |
| **References** | `p. 62–63` | Grouped citation entries | 0 | Stops cleanly before Appendices |

- **Speed**: ~9.4 seconds warm average on CPU (down from 45–60s+).
- **Memory**: `< 500 MB` steady-state RAM (~16.4 MB incremental per document warm), 100% offline, zero external AI APIs.

---

## 📊 Backend Benchmarks (CPU-Only — Ryzen 5 4600G, 16 GB RAM, Windows 11)

Measured directly against the live local FastAPI server (`http://127.0.0.1:8000`) and `imrad_extractor.py` across 20 sequential trials per endpoint (`0%` errors) and 4 full-text undergraduate theses (52–138 pages):

### API & Retrieval Latency

| Endpoint | Min (ms) | Mean (ms) | Median / P50 (ms) | P95 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|
| **Health Check** (`GET /system/health`) | 2.03 | 5.54 | **2.56** | 24.22 | 27.00 |
| **Browse Catalog** (`GET /papers/search?sort=newest`) | 27.12 | 36.19 | **30.02** | 56.75 | 58.39 |
| **Semantic Search (Short Query)** | 27.41 | 33.49 | **31.19** | 46.07 | 52.83 |
| **Semantic Search (Multi-Concept Query)** | 25.21 | 35.55 | **29.27** | 50.79 | 58.46 |
| **Paper Detail Fetch** (`GET /papers/{id}`) | 22.20 | 38.53 | **37.05** | 50.19 | 66.91 |
| **Recommendations — Cold Miss** | — | — | **756.84** | — | — |
| **Recommendations — Cached (Auto-Invalidated)** | 1.56 | — | **1.74** | 2.13 | 2.17 |

### Concurrency, Ranking Accuracy & IMRAD Extraction

| Benchmark Category | Metric | Measured Result |
|---|---|---|
| **Concurrent Load** *(10 simultaneous users, 30 searches)* | Throughput / P95 / Error Rate | **36.08 req/s** · **350.48 ms P95** · **0.00% errors** |
| **Retrieval Quality** *(8 natural-language queries)* | Top-1 Accuracy / MRR / Margin | **100.0% (8/8)** · **MRR 1.0000** · **+0.278 vs. Rank #2** |
| **IMRAD PDF Extraction** *(Warm avg across 80–138 pp. PDFs)* | Time / Throughput / Chapters / RAM | **9.44 s** · **11.08 pp/s** · **20/20 (100%)** · **~16.4 MB** |

---

## 📂 Project Structure

```text
lumia_retrieval_bert/
├── app/
│   ├── api/endpoints/                   # auth.py, papers.py, users.py, logs.py
│   ├── core/                            # config.py, database.py, hash.py, security.py, task_manager.py
│   ├── models/                          # SQLAlchemy ORM models (Paper, Student, AuthorizedUser, ActivityLog, etc.)
│   ├── schemas/                         # Pydantic v2 request/response schemas
│   ├── services/
│   │   ├── imrad_extractor.py           # Single-pass PyMuPDF layout + TOC + vector-diagram IMRAD engine
│   │   ├── imrad_service.py             # IMRAD facade & Qdrant multi-vector builder
│   │   ├── imrad_structure_service.py   # Structured JSON block builder for frontend rendering
│   │   ├── imrad_summary_service.py     # Zero-latency local section passthrough
│   │   ├── ocr_service.py               # PDF metadata extraction, PyMuPDF thumbnails & lazy OCR fallback
│   │   ├── embedding_service.py         # Local multi-qa-MiniLM-L6-cos-v1 (384-d) encoder
│   │   ├── vector_db.py                 # Qdrant local multi-vector search & recommendation engine
│   │   └── logging_service.py           # Unified [YYYY-MM-DD HH:MM:SS] terminal & file logger
│   └── main.py                          # FastAPI app, CORS, health/info endpoints, DB auto-init
├── for_fut_integ/                       # Categorized archive for future upgrades (see for_fut_integ/INDEX.md)
│   ├── training/                        # Retired DistilBERT training script & heading CSV
│   ├── ocr_scanned_pdfs/                # Guide for adding Tesseract/Poppler OCR on scanned books
│   ├── migrations/                      # Legacy one-off SQLite migration scripts
│   └── legacy_logs/                     # Pre-overhaul defense evaluation logs & schema
├── models/multi-qa-MiniLM-L6-cos-v1/    # Local offline embedding model weights
├── log_config.json                      # Uvicorn timestamped server & HTTP access log config
├── lumia.bat                            # Windows launcher (--reload-dir app --log-config log_config.json)
└── requirements.txt                     # Lean CPU-friendly Python dependencies
```

---

## 🚀 Getting Started

```powershell
# 1. Create virtual environment (Python 3.11 or 3.12)
python -m venv venv
.\venv\Scripts\activate

# 2. Install CPU-only PyTorch + lean dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Seed an Admin account (DB tables auto-create on startup)
python create_admin.py admin admin123 "System Admin"

# 4. Launch backend server
.\lumia.bat
```

Interactive OpenAPI docs: **`http://127.0.0.1:8000/docs`**
