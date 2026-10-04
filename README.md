<div align="center">

# 🔬 LUMIA — Smart Research Retrieval, Archiving & Recommendation Engine

**High-Performance Semantic Academic Discovery System with Multi-Vector IMRAD Awareness**

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Sentence--Transformers](https://img.shields.io/badge/Sentence--Transformers-FFA000?style=for-the-badge&logo=huggingface&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC2626?style=for-the-badge&logo=qdrant&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

</div>

---

## 📖 Overview

**LUMIA Backend** is an AI-powered retrieval, indexing, and recommendation engine designed for academic research papers. Built on **FastAPI**, **Sentence-Transformers (BERT-NLP)**, **Qdrant Vector Database**, and **SQLite**, it provides section-aware academic information discovery.

Traditional keyword search fails when researchers search using conceptual phrasing or when searching within specific research dimensions (e.g., finding papers with comparable *Methodologies* or *Results* rather than similar general topics). LUMIA solves this by decomposing research papers into **IMRAD structures** (Introduction, Methods, Results, Discussion) and generating **multi-vector representations** in 384-dimensional vector space.

---

## ✨ Core Features

| Feature | Description |
|---|---|
| 📑 **Multi-Vector IMRAD Indexing** | Decomposes papers into Title, Abstract, Introduction, Methods, Results, and Discussion, indexing them into 6 distinct named vector collections in Qdrant. |
| 🔍 **Hybrid Retrieval Engine** | Unifies SQL lexical filtering and BERT semantic dense-vector retrieval with custom score calibration. |
| 🎯 **Section-Targeted Search** | Target queries to specific paper sections (e.g. `?section=methods`) to discover shared experimental techniques across different research domains. |
| 🤖 **Automated OCR & Extraction** | Pipeline integrating PyMuPDF/pdf2image and Tesseract OCR with regex heuristic structure extraction. |
| ⚡ **Contextual Recommendations** | Generates recommendations using methodology and finding embeddings for precise conceptual matching. |
| 🛡️ **Role-Based Access Control (RBAC)** | Granular permissions across `User`, `Faculty`, and `Admin` tiers backed by JWT auth and bcrypt hashing. |
| 📊 **Audit Logs & Citation Analytics** | Comprehensive query analytics, citation tracking (BibTeX, APA, IEEE), and bookmark metrics. |

---

## 🏗️ System Architecture

```mermaid
flowchart TB
    subgraph Client["🖥️ Clients & Frontends"]
        SPA["Lumia Vue 3 Frontend"]
        CLI["API Consumer / Scripts"]
    end

    subgraph API["⚡ FastAPI Application Gateway"]
        Auth["Auth Router (JWT / RBAC)"]
        PaperEP["Papers Router (/api/v1/papers)"]
        LogEP["Audit Log Router"]
        UserEP["User Management Router"]
    end

    subgraph CoreServices["🧠 Core Processing Engine"]
        OCR["OCR Service<br/>(Pypdf + Tesseract + Poppler)"]
        IMRAD["IMRAD Structure Service<br/>(Discovery & Heuristic Parsing)"]
        EMB["Embedding Service<br/>(Sentence-Transformers MiniLM-L6)"]
        VDB["Vector DB Service<br/>(Qdrant Named Vectors)"]
        ML["ML Service<br/>(Similarity Calibration)"]
    end

    subgraph Storage["💾 Persistence Layer"]
        QDRANT[("Qdrant Vector DB<br/>Named Vectors: 384-dim")]
        SQLITE[("SQLite Database<br/>Metadata, Users, Logs")]
        FS[("PDF Storage Directory<br/>static/pdf_storage/")]
    end

    SPA --> API
    CLI --> API
    API --> Auth
    API --> PaperEP
    PaperEP --> OCR
    OCR --> IMRAD
    IMRAD --> EMB
    EMB --> VDB
    VDB <--> QDRANT
    PaperEP <--> SQLITE
    PaperEP --> FS
```

Detailed architectural diagrams, endpoint schemas, and data pipelines are available in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## 🧰 Tech Stack

| Category | Technology |
|---|---|
| **API Framework** | **FastAPI** (Python 3.10+), Uvicorn, Pydantic v2 |
| **Embeddings & NLP** | **Sentence-Transformers** (`multi-qa-MiniLM-L6-cos-v1`), PyTorch |
| **Vector Engine** | **Qdrant** (Multi-named vector mode: Title, Abstract, Intro, Methods, Results, Discussion) |
| **Relational Database** | **SQLite** / SQLAlchemy ORM with foreign key cascades |
| **Document Processing** | **PyPDF**, **PyTesseract**, **Poppler-utils**, **Pillow** |
| **Authentication** | **OAuth2 with Password Bearer**, Python-JOSE (JWT), Passlib (Bcrypt) |
| **Deployment** | **Docker**, Docker Compose, PowerShell automation scripts |

---

## 📂 Project Structure

```text
lumia_retrieval_bert/
├── app/
│   ├── api/
│   │   ├── deps.py                      # Database & Auth dependency injection
│   │   └── endpoints/
│   │       ├── auth.py                  # Login, registration, token generation
│   │       ├── papers.py                # CRUD, upload pipeline, search, similarity
│   │       ├── users.py                 # Profile management & role assignment
│   │       └── logs.py                  # Audit logs & analytics
│   ├── core/
│   │   ├── config.py                    # Environment settings & model parameters
│   │   ├── database.py                  # SQLite engine & session maker
│   │   ├── hash.py                      # Password hashing utilities
│   │   ├── security.py                  # JWT validation & encryption
│   │   └── task_manager.py              # Background tasks handling
│   ├── models/                          # SQLAlchemy ORM models (Paper, User, Author, etc.)
│   ├── schemas/                         # Pydantic request/response validation schemas
│   ├── services/
│   │   ├── ocr_service.py               # PDF rendering & Tesseract text extraction
│   │   ├── imrad_structure_service.py   # Heuristic segmentation of academic sections
│   │   ├── embedding_service.py         # PyTorch sentence vector generation
│   │   ├── vector_db.py                 # Qdrant client & multi-vector indexing
│   │   ├── ml_service.py                # Hybrid scoring & recommendation math
│   │   └── logging_service.py           # Activity log dispatcher
│   └── main.py                          # FastAPI application initialization & middleware
├── data/                                # Local persistence for Qdrant and SQLite
├── evaluation_logs/                     # Model evaluation & retrieval metrics
├── training_scripts/                    # Fine-tuning & BERT embedding benchmarks
├── docker-compose.yml                   # Containerized runtime configuration
├── Dockerfile                           # Production container specification
├── lumia.bat / setup_local.ps1          # Windows developer launch scripts
└── requirements.txt                     # Python package dependencies
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.10 or higher
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) added to system `PATH`
- [Poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases/) added to system `PATH`

### 2. Environment Setup

```powershell
# Clone the repository
git clone https://github.com/lowlevelpabi/lumia_retrieval_bert.git
cd lumia_retrieval_bert

# Run automated setup script
./setup_local.ps1
```

Or manually:
```bash
python -m venv venv
./venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env
python create_admin.py
python -m uvicorn app.main:app --reload --port 8000
```

Access the interactive OpenAPI Swagger documentation at: **`http://localhost:8000/docs`**.

---

## 📚 Documentation Links

- **[Feature Deep Dive & Workflows](docs/FEATURES.md)**
- **[System Architecture & Pipeline Mechanics](docs/ARCHITECTURE.md)**

---

<div align="center">

**© LUMIA Academic Information Retrieval Project**

</div>
