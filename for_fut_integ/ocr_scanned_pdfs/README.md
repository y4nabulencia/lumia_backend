# Scanned / Image-Only PDF OCR Integration Guide

Digital soft-copy theses (exported from Word, Google Docs, or LaTeX) are parsed directly by **PyMuPDF** (`app/services/imrad_extractor.py`) with **zero OCR needed**.

If you want to support **photographed or flatbed-scanned hardbound thesis books** (image-only PDFs with no selectable text layer) in the future:

1. Install the optional OCR Python packages into `venv`:
   ```powershell
   .\venv\Scripts\pip.exe install pytesseract pdf2image
   # Optional (heavier, slower on CPU):
   # .\venv\Scripts\pip.exe install easyocr
   ```
2. Place portable Windows binaries in `lumia_retrieval_bert/additionals/`:
   - `additionals/Tesseract-OCR/tesseract.exe`
   - `additionals/poppler/bin/pdftoppm.exe`
3. `app/services/ocr_service.py` already detects `additionals/` automatically and triggers OCR supplement whenever >60% of a PDF's pages have fewer than 50 characters of native text.
