# 📖 LUMIA Backend: Feature Deep Dive & Workflows

Comprehensive functional documentation of the LUMIA research paper retrieval and indexing system.

[← Back to README](../README.md)

---

## 1. Multi-Vector IMRAD Semantic Indexing

Academic research papers follow standard discourse conventions, typically adhering to the **IMRAD format** (Introduction, Methods, Results, and Discussion).

Instead of treating the entire PDF document as a single monolithic block of text, LUMIA splits and indexes papers across **six independent vectors** stored simultaneously in Qdrant:

```text
Paper Document
  ├── 1. Title Vector         (384 dimensions)
  ├── 2. Abstract Vector      (384 dimensions)
  ├── 3. Introduction Vector  (384 dimensions)
  ├── 4. Methods Vector       (384 dimensions)
  ├── 5. Results Vector       (384 dimensions)
  └── 6. Discussion Vector    (384 dimensions)
```

### Why Section-Aware Retrieval Matters
1. **Methodology Matching**: Researchers frequently want to know: *"Has anyone applied Graph Neural Networks to this specific domain?"* Searching the full document often returns papers that only mention the term in their introduction. Searching the `methods` vector pinpoints papers that actively employ the technique.
2. **Result Verification**: Allows direct conceptual comparison of findings without dilution from lengthy background surveys.

---

## 2. Ingestion & Extraction Pipeline

When an academic paper is uploaded, it transitions through a multi-stage validation, extraction, and embedding lifecycle:

```mermaid
sequenceDiagram
    autonumber
    actor User as Researcher / Faculty
    participant API as FastAPI Router (/api/v1/papers/upload)
    participant OCR as OCR Service (PyPDF / Tesseract)
    participant IMRAD as IMRAD Structure Service
    participant Embed as Sentence-Transformers
    participant VDB as Qdrant Vector DB
    participant DB as SQLite DB

    User->>API: Upload PDF + Metadata
    API->>OCR: Extract raw text & render page thumbnails
    OCR-->>API: Extracted raw text stream
    API->>IMRAD: Parse structural boundaries (Title, Abstract, I, M, R, D)
    IMRAD-->>API: Structured Sections Dict
    API->>Embed: Generate 384-d dense embeddings for each section
    Embed-->>API: Multi-vector set
    API->>VDB: Upsert point with 6 named vectors + payload
    API->>DB: Store relational paper record, authors, citation counts
    API-->>User: 201 Created (Paper Model + Extraction Summary)
```

---

## 3. Hybrid Retrieval Engine

LUMIA provides a hybrid search approach combining keyword precision with semantic breadth:

```text
Search Query: "deep learning semantic segmentation for satellite imagery"
  │
  ├── [Lexical Path] ──> SQL LIKE / FTS on Title, Keywords, and Abstract
  │
  └── [Semantic Path] ─> Dense vector search in Qdrant across target section (default: Abstract/Title)
         │
         └── Vector Similarity Threshold: Cosine similarity score >= 0.65
  │
  └───> Score Fusion & Normalization ──> Ranked Results
```

### Query Filtering Capabilities
- **Section Selection**: Target queries explicitly to `abstract`, `introduction`, `methods`, `results`, or `discussion`.
- **Department & Academic Program**: Filter by university department or degree specialization.
- **Year Range**: Restrict to recent publications (e.g., last 3 years, last 5 years, or custom range).
- **Authors**: Filter by recognized academic contributors.

---

## 4. Academic Recommendation Engine

LUMIA includes recommendation modes:
- **Global Similarity**: Finds papers with similar high-level research objectives by calculating cosine similarity over composite Abstract + Title vectors.
- **Methodological Narrow Down**: Computes vector distance strictly between the **Methods** vector of the source paper and all indexed papers in the repository, surfacing papers that share experimental designs even when addressing different problems.

---

## 5. Security & Role-Based Access Control (RBAC)

The system enforces three user tiers:

| Role | Privileges |
|---|---|
| **User (Student / Guest)** | Search papers, read public abstracts, view citations, download approved PDFs, manage personal bookmarks. |
| **Faculty** | All User permissions + Upload new research papers, edit metadata, trigger manual re-indexing. |
| **Admin** | All Faculty permissions + User account management, delete papers, view system audit logs, execute database cleanup. |

Authentication uses industry-standard JSON Web Tokens (JWT) signed with HMAC-SHA256, alongside secure bcrypt password hashing.

---

[← System Architecture](ARCHITECTURE.md) · [Back to README →](../README.md)
