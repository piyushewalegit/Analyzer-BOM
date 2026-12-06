# BOM Extraction System — Analyzer Tensor Technologies Challenge

A general-purpose Python pipeline that reads mechanical engineering drawing PDFs (both machine-readable CAD PDFs and scanned image-based sheets), detects every Bill of Materials (BOM) / Parts List table on every page, normalizes fields, and outputs structured JSON files.

## Features

- **Hybrid Vector + Scanned Pipeline**: Automatically classifies each page as vector-text or scanned/image-only and routes it through the appropriate extraction path.
- **General Table Detection**:
  - **Ruled / Lattice Tables**: Extracts tables from vector line segments (avoiding outer sheet-frame merging and adjacent title-block bleed) and via OpenCV morphological cell-clustering on scanned pages.
  - **Borderless / Striped Tables**: Detects unruled tables using header keyword clustering, column X-interval mapping, and vertical anchor-Y row grouping (handling vertically centered `qty` / `item` cells beside 2-line stacked cells).
- **Distractor Filtering**: Rejects title blocks, revision tables, drawing lists, hole tables, weld tables, tolerance boxes, and general notes.
- **Flexible Schema & Reading Order**:
  - Maps varied column names (`ITEM`, `FIND NO.`, `Pos.`, `S.NO.`, `no.`, `QTY REQD`, `Article No.`, `DRG. NO.`, `Nomenclature`, `Designation`, `MATL / SPEC`, etc.) in any column order.
  - Supports both top-down and bottom-up BOM tables (including BOMs stacked directly above a title block).
- **Data Normalization**:
  - Preserves item numbers as printed (including alphanumeric items like `K1`–`K5`).
  - Converts blank/`-` part numbers and materials to `null`.
  - Joins wrapped description lines with single spaces and splits stacked `description / part_number` cells.
  - Converts decimal commas (`2,5`) to decimal points (`2.5`), preserves `"AR"` and `"REF"`, and splits `"1 SET"` into `quantity: 1` with `extra.unit = "SET"`.
  - Excludes deleted, cancelled, omitted, and `not used` rows.
  - Resolves ditto marks (`"`, `-DO-`, `do.`) from the previous row.
  - Captures auxiliary columns (`unit`, `level`, `weight_kg`, `size`, `remarks`, etc.) inside `extra`.
- **Stretch Features**:
  - Extracts the sheet's `assembly` / drawing number from the title block or list banner.
  - Merges side-by-side same-page BOM continuations (e.g., `parts list` + `parts list (cont.)`).
  - Performs drawing `balloon_check` (`rows_without_balloon`, `balloons_without_row`) while ignoring outer border grid references.

## Technology Stack

- **PyMuPDF (`pymupdf`)**: Fast PDF reading, word/span typography extraction (font size & color for stacked cells), vector line/circle geometry, and high-DPI page rendering for scanned sheets.
- **pdfplumber**: Secondary fallback for vector ruled table detection.
- **OpenCV (`opencv-python`) & NumPy**: Image preprocessing (grayscale conversion, Hough-line deskewing, connected-component speckle removal), morphological grid/cell detection, and scanned balloon circle detection.
- **Tesseract OCR (`pytesseract`)**: Offline OCR for full-page word detection and cropped-interior single-cell OCR on scanned pages.

No hosted AI services or LLM APIs are used at runtime.

## Installation

### 1. Python Environment

Python 3.10+ (tested on Python 3.12) is recommended:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Tesseract OCR Setup

- **Windows**: Install Tesseract OCR (e.g., UB-Mannheim build `tesseract-ocr-w64-setup` or `winget install UB-Mannheim.TesseractOCR`). The extractor automatically checks `PATH`, `TESSERACT_CMD`, `C:\Program Files\Tesseract-OCR\tesseract.exe`, and `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`.

  
### 3. To get output and validate
```powershell
.\.venv\Scripts\python.exe extract.py analyzer-tensor-bom-challenge-pack output
.\.venv\Scripts\python.exe analyzer-tensor-bom-challenge-pack\score.py --validate output
```


## Usage

Run extraction on a folder of PDFs:

```bash
python extract.py <input_dir> <output_dir>
```

Example:

```bash
python extract.py analyzer-tensor-bom-challenge-pack/ output/
```

Optional flag:
- `--dpi 300`: Rendering DPI for scanned pages (default: `300`).

Validate the generated JSON structure using the provided validator:

```bash
python analyzer-tensor-bom-challenge-pack/score.py --validate output/
```

## Output Format

One `<pdf-stem>.json` file is created per input PDF, containing every page (1-based indexing) with `"boms": []` on pages without BOMs:

```json
{
  "file": "drawing-set-1.pdf",
  "pages": [
    { "page": 1, "boms": [] },
    {
      "page": 2,
      "boms": [
        {
          "assembly": "KMW-200-000",
          "rows": [
            {
              "item": "1",
              "part_number": "KMW-210-000",
              "description": "DRIVE END BEARING ASSY",
              "material": null,
              "quantity": 1,
              "extra": {}
            }
          ]
        }
      ],
      "balloon_check": {
        "rows_without_balloon": [],
        "balloons_without_row": []
      }
    }
  ]
}
```

## Project Structure

```text
├── src/
│   ├── pdf_reader.py       # PDF loading, text/geometry extraction, scan detection
│   ├── ocr_processor.py    # Deskewing, despeckling, morphological grids, Tesseract OCR
│   ├── table_detector.py   # Ruled & borderless table detection, BOM vs non-BOM filter
│   ├── bom_extractor.py    # Column mapping, stacked/merged rows, assembly & balloons
│   ├── data_normalizer.py  # Field cleaning, ditto resolution, quantity/deleted rules
│   └── json_exporter.py    # JSON serialization
├── extract.py              # CLI entry point
├── requirements.txt
├── README.md
└── NOTES.md
```

## Known Limitations

- Scanned borderless/striped tables rely on full-page OCR (`--psm 3`) word boxes, which can miss low-contrast or small gray sub-lines compared to vector text extraction.
- On scanned drawings, faint or broken balloon circles can occasionally be missed by contour circularity checks.
- Very small or noisy scanned cells (e.g., `1`, `2`, `45H`) may still incur occasional Tesseract character substitutions.
