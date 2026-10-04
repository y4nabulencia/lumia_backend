# 🏗️ LUMIA Backend: Architecture & Technical Deep Dive

Detailed architecture, database schemas, and service interaction design for the LUMIA system.

[← Back to README](../README.md)

---

## 1. System Topology

```mermaid
flowchart TD
    Client["Client Request (REST / JSON)"] --> Main["FastAPI (app/main.py)"]
    
    subgraph Routing["API Gateway & Middleware"]
        Main --> CORS["CORSMiddleware"]
        Main --> AuthRouter["app/api/endpoints/auth.py"]
        Main --> PaperRouter["app/api/endpoints/papers.py"]
        Main --> UserRouter["app/api/endpoints/users.py"]
        Main --> LogRouter["app/api/endpoints/logs.py"]
    end

    subgraph DependencyInjection["Dependency Providers (app/api/deps.py)"]
        DBSession["get_db() -> SQLAlchemy Session"]
        CurrentUser["get_current_user() -> User"]
        RoleCheck["require_role(Admin / Faculty / User)"]
    end

    PaperRouter --> DBSession
    PaperRouter --> CurrentUser
    PaperRouter --> RoleCheck

    subgraph ServiceLayer["Specialized Services (app/services/)"]
        OCR["ocr_service.py"]
        IMRAD["imrad_structure_service.py"]
        EMB["embedding_service.py"]
        VDB["vector_db.py"]
        ML["ml_service.py"]
    end

    PaperRouter --> OCR
    PaperRouter --> IMRAD
    PaperRouter --> EMB
    PaperRouter --> VDB
    PaperRouter --> ML

    subgraph StorageLayer["Data & Persistence Layer"]
        SQLite[("SQLite: data/lumia.db")]
        Qdrant[("Qdrant Local Storage: data/qdrant/")]
        PDFStore[("Filesystem: static/pdf_storage/")]
    end

    DBSession <--> SQLite
    VDB <--> Qdrant
    OCR <--> PDFStore
```

---

## 2. Relational Database Schema (SQLAlchemy / SQLite)

```mermaid
erDiagram
    USERS ||--o{ BOOKMARKS : creates
    USERS ||--o{ ACTIVITY_LOGS : generates
    PAPERS ||--o{ BOOKMARKS : contains
    PAPERS ||--o{ CITATIONS : receives
    PAPERS }|--|{ AUTHORS : written_by

    USERS {
        int id PK
        string email UK
        string username UK
        string hashed_password
        string role "ADMIN | FACULTY | USER"
        boolean is_active
        datetime created_at
    }

    PAPERS {
        int id PK
        string title
        text abstract
        text introduction
        text methods
        text results
        text discussion
        string department
        string degree_program
        int publication_year
        string pdf_path
        int view_count
        int download_count
        datetime created_at
    }

    AUTHORS {
        int id PK
        string name
        string email
        string affiliation
    }

    BOOKMARKS {
        int id PK
        int user_id FK
        int paper_id FK
        datetime created_at
    }

    CITATIONS {
        int id PK
        int paper_id FK
        string citation_format "APA | IEEE | BIBTEX"
        text formatted_text
    }

    ACTIVITY_LOGS {
        int id PK
        int user_id FK
        string action
        string details
        string ip_address
        datetime timestamp
    }
```

---

## 3. Vector Database Structure (Qdrant)

The Qdrant collection is configured with **multi-named vector points**:

- **Collection Name**: `research_papers`
- **Distance Metric**: `Cosine`
- **Vector Dimensions**: `384` (MiniLM model output)

Each point has the following vector structure:
```json
{
  "id": 104,
  "vectors": {
    "title": [0.021, -0.043, 0.089, "..."],
    "abstract": [-0.012, 0.091, 0.034, "..."],
    "introduction": [0.038, -0.022, 0.044, "..."],
    "methods": [0.082, 0.011, -0.094, "..."],
    "results": [-0.034, 0.055, 0.012, "..."],
    "discussion": [0.015, -0.061, 0.028, "..."]
  },
  "payload": {
    "paper_id": 104,
    "title": "Deep Transfer Learning for Medical Imaging Analysis",
    "department": "Computer Science",
    "year": 2024,
    "degree_program": "Master of Science in Information Technology"
  }
}
```

---

## 4. API Endpoints Reference

### Authentication (`/api/v1/auth`)
- `POST /login`: OAuth2 form body (`username`, `password`), returns JWT bearer token.
- `POST /register`: Registers standard user account.
- `GET /me`: Returns authenticated user profile and active permissions.

### Papers & Retrieval (`/api/v1/papers`)
- `GET /`: Search and list papers with full filter parameters (`q`, `section`, `department`, `year_from`, `year_to`, `skip`, `limit`).
- `POST /upload`: Multipart upload with PDF file, extracts text, generates embeddings, and saves metadata.
- `GET /{id}`: Fetch detailed paper metadata and IMRAD sections.
- `GET /{id}/recommendations`: Returns ranked list of similar papers using multi-vector similarity.
- `GET /{id}/citations`: Generates formatted APA, IEEE, and BibTeX citations.
- `POST /{id}/bookmark`: Toggles user bookmark on paper.

### Admin & Auditing (`/api/v1/logs`, `/api/v1/users`)
- `GET /api/v1/logs`: System activity audit trail.
- `GET /api/v1/users`: List registered accounts.
- `PUT /api/v1/users/{id}/role`: Elevate or alter user privilege level.

---

[← Features](FEATURES.md) · [Back to README →](../README.md)
