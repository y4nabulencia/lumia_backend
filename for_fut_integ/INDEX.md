# Future Integration Archive (`for_fut_integ/`)

Files in this directory were retired during the **Lightweight Structure-First IMRAD Overhaul** so the active backend stays fast (~8s per 138-page PDF on CPU, `<500 MB` RAM) and dependency-light. They are categorized and preserved here in case you want to re-integrate them later (e.g., scanned hardbound book OCR or custom fine-tuning).

---

## Index

| Category | Path | Original Purpose | How to Re-Integrate |
|---|---|---|---|
| **Training & Datasets** | `training/colab_train_imrad.py` | Google Colab script for fine-tuning a 9-class DistilBERT IMRAD heading classifier. | Run on Colab with a labeled CSV and save checkpoint to `models/distilbert_imrad_model/`. |
| **Training & Datasets** | `training/imrad_headings.csv` | Historical labeled heading dataset used for NLI / DistilBERT experiments. | Reuse as seed data if training a layout-aware classifier later. |
| **Scanned PDF OCR** | `ocr_scanned_pdfs/README.md` | Setup guide for re-enabling Tesseract / Poppler / EasyOCR on image-only scanned book PDFs. | Install `pytesseract`, `pdf2image`, and place `Tesseract-OCR` + `poppler` binaries in `additionals/`. |
| **Legacy Migrations** | `migrations/` (`migrate.py`, `migrate_role.py`, `add_media_column.py`, `add_references_column.py`, `fix_migration.py`, `list_tables.py`, `migrate_v2.py`) | One-off SQLite schema migration helpers from earlier thesis iterations. | Only needed if upgrading an old pre-v1.2 `thesis.db` file. Fresh DBs auto-initialize via `init_db()` in `app/main.py`. |
| **Legacy Logs & Schema** | `legacy_logs/evaluation_log_04-12-26.txt` | Defense-week server evaluation log (before overhaul). | Reference benchmark for comparing old vs. new extraction speed and accuracy. |
| **Legacy Logs & Schema** | `legacy_logs/current_schema.txt` | Historical database schema snapshot. | Reference only. |
