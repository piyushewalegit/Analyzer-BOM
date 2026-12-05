# Technical Notes — BOM Extraction System

## 1. Extraction Approach

The pipeline processes every PDF page independently through a unified, layout-agnostic workflow without any hardcoded page numbers, coordinates, or drawing-set-specific branches:

1. **Page Classification (`src/pdf_reader.py`)**:
   - Inspects PyMuPDF text words and embedded images. Pages with a usable vector text layer go through vector extraction; image-only or sparse-text pages are rendered at 300 DPI for OCR.
   - Extracts the sheet's inner drawing frame rectangle so outer border grid references (`1–8`, `A–F`, `a–f`) and zone tick marks are excluded cleanly.

2. **Table Detection (`src/table_detector.py`, `src/ocr_processor.py`)**:
   - **Vector ruled tables**: Reconstructs lattice grids from PyMuPDF horizontal/vertical line segments clipped to the inner frame (preventing outer border merging and adjacent title-block bleed), with `pdfplumber` as a fallback.
   - **Borderless / striped tables**: Groups words into lines, finds BOM header runs (including multiple side-by-side tables), and clusters rows using vertical anchor-Y centers from the `item` / `qty` column so vertically centered numbers align cleanly with multi-line stacked cells.
   - **Scanned pages**: Deskews using Hough line angles, removes tiny salt-and-pepper scan speckles via connected components, detects rectangular table cells via OpenCV morphology + connected-component clustering (splitting vertically when column structure changes so BOMs above title blocks stay isolated), and runs cropped-interior single-cell Tesseract OCR.
   - **BOM vs. Non-BOM classification**: Scores header rows using flexible synonym matching and rejects drawing lists, revision tables, hole tables, weld tables, title blocks, and notes.

3. **Extraction, Normalization & Stretch Features (`src/bom_extractor.py`, `src/data_normalizer.py`)**:
   - Supports top-down and bottom-up tables (including tables sitting directly above a title block).
   - Splits stacked `description / part_number` cells using both typography metadata (font size/color) and part-code regexes.
   - Drops deleted/cancelled/omitted/`not used` rows, resolves ditto marks (`"`, `-DO-`, `do.`), converts decimal commas to points, preserves `"AR"` / `"REF"`, splits `"1 SET"` into `quantity: 1` + `extra.unit: "SET"`, and captures `unit`, `level`, `weight_kg`, `size`, and `remarks` in `extra`.
   - Extracts `assembly` drawing numbers from the title block/banner and computes drawing `balloon_check` using vector Bezier circles / OpenCV contour circularity.

## 2. What Works Well

- **Core vector pages (Sets 1–4)**: Page classification, distractor rejection (`DRAWING LIST`, `WELD TABLE`, `HOLE TABLE`, `REVISIONS`, title blocks), column mapping, bottom-up reading, merged/wrapped/stacked cells, ditto marks, deleted rows, and decimal commas work reliably across all four office styles.
- **Same-page continuations & multi-BOM pages**: Side-by-side split BOMs (`drawing-set-1.pdf` p2, `drawing-set-4.pdf` p1) merge cleanly in order, while distinct BOMs on the same page (`drawing-set-4.pdf` p4: `parts` + `fixing kit MB-290`) stay separate.
- **Scanned ruled tables**: Cropped-interior cell OCR + column-consistent grid splitting recovers BOMs on scanned sheets (`drawing-set-1.pdf` p5 & p12, `drawing-set-2.pdf` p4 & p9, `drawing-set-3.pdf` p4 & p11, and `drawing-set-5-scanned.pdf`).
- **Stretch features**: `assembly` extraction and `balloon_check` match expected mismatches on vector drawing pages (e.g., `drawing-set-1.pdf` p3 missing item `8` / extra balloon `12`; `drawing-set-2.pdf` p1 missing `21`; `drawing-set-4.pdf` p6 extra `10`).

## 3. What Fails & Known Limitations

- **Scanned borderless/striped tables (`drawing-set-4.pdf` p2 & p9)**: Because borderless detection on scans relies on full-page Tesseract `--psm 3` word boxes, low-contrast gray stacked part numbers (`MB-100-01`) or small row tokens can occasionally be missed or misgrouped (e.g., p9 extracts 3 of 4 rows).
- **Single-character / small scanned cell OCR**: Tesseract occasionally misreads isolated thin digits or short alphanumeric codes in small scanned cells (e.g., `2` -> `zt`, `11` -> `141`, `45H` -> `SHO`).
- **Scanned balloon cross-check**: On noisy or speckled scanned sheets, `cv2.findContours` circularity either misses broken balloon circles or picks up round drawing features/noise as false balloons, making `balloon_check` far less reliable on scans than on vector drawings.
- **Cross-page continuations**: Multi-page BOMs (`drawing-set-3.pdf` p3–p4) are kept per page (`page: 3` and `page: 4`) to match the per-page schema expected by `score.py`, rather than collapsing page 4's rows into page 3.

## 4. What I Would Do With Another Week

1. **Row-strip cropping for scanned borderless tables**: Detect alternating shaded row strips or horizontal header rules on scanned borderless tables and run targeted row/column-crop OCR instead of relying on full-page `--psm 3` word boxes.
2. **Domain-aware OCR post-correction**: Use column-role context (e.g. sequential integers in `item`, numeric/unit patterns in `quantity`) with Tesseract confidence scores to re-OCR low-confidence `item`/`quantity` cells at higher upscale/different PSMs.
3. **Improved scanned balloon detection**: Combine Hough circles / template matching with leader-line tracing to distinguish true part balloons from bolt holes and dimension text on scanned sheets.
4. **Unit test suite**: Add automated regression tests for `data_normalizer`, `table_detector` header classification, and synthetic edge-case tables.
5. **Add a UI to the project**:Can also add a UI so user can use it efficiently to extract the BOM data.
