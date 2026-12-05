"""CLI entry point for the BOM Extraction System."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Any

import fitz
import pdfplumber

from src.bom_extractor import extract_page_boms
from src.json_exporter import build_pdf_result, write_json_output
from src.ocr_processor import configure_tesseract
from src.pdf_reader import load_pdf_pages
from src.table_detector import detect_bom_tables


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bom_extractor")


def process_pdf(pdf_path: str, output_dir: str, ocr_dpi: int = 300) -> str:
    """Process one PDF file and write its structured BOM JSON output."""
    filename = os.path.basename(pdf_path)
    stem = os.path.splitext(filename)[0]
    out_path = os.path.join(output_dir, f"{stem}.json")

    logger.info("Processing %s ...", filename)
    t0 = time.perf_counter()

    fitz_doc = fitz.open(pdf_path)
    plumber_doc = pdfplumber.open(pdf_path)

    try:
        pages_data = load_pdf_pages(fitz_doc)
        page_entries: list[dict[str, Any]] = []
        total_boms = 0
        total_rows = 0

        for idx, page_data in enumerate(pages_data):
            page_entry: dict[str, Any] = {"page": page_data.page_num, "boms": []}
            try:
                plumber_page = plumber_doc.pages[idx] if not page_data.is_scanned else None
                bom_tables, words = detect_bom_tables(
                    page_data, plumber_page=plumber_page, ocr_dpi=ocr_dpi
                )
                boms, balloon_check = extract_page_boms(page_data, bom_tables, words)
                page_entry["boms"] = boms
                if boms and balloon_check is not None:
                    page_entry["balloon_check"] = balloon_check

                row_cnt = sum(len(b.get("rows", [])) for b in boms)
                total_boms += len(boms)
                total_rows += row_cnt
                kind = "SCAN" if page_data.is_scanned else "TEXT"
                logger.info(
                    "  Page %2d/%d [%s]: %d BOM(s), %d row(s)",
                    page_data.page_num,
                    len(pages_data),
                    kind,
                    len(boms),
                    row_cnt,
                )
            except Exception as exc:  # noqa: BLE001 - isolate page failures
                logger.error(
                    "  Page %d failed in %s: %s",
                    page_data.page_num,
                    filename,
                    exc,
                )
            page_entries.append(page_entry)

        result = build_pdf_result(filename, page_entries)
        write_json_output(result, out_path)
        elapsed = time.perf_counter() - t0
        logger.info(
            "Finished %s -> %s (%d BOMs, %d rows in %.1fs)",
            filename,
            out_path,
            total_boms,
            total_rows,
            elapsed,
        )
    finally:
        fitz_doc.close()
        plumber_doc.close()

    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract Bills of Materials (BOMs) from engineering drawing PDFs."
    )
    parser.add_argument("input_dir", help="Directory containing input PDF files")
    parser.add_argument("output_dir", help="Directory where JSON outputs will be saved")
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI used when rendering scanned pages for OCR (default: 300)",
    )
    args = parser.parse_args(argv)

    if not os.path.isdir(args.input_dir):
        logger.error("Input directory does not exist: %s", args.input_dir)
        return 1

    os.makedirs(args.output_dir, exist_ok=True)
    tess = configure_tesseract()
    if tess:
        logger.info("Using Tesseract OCR at: %s", tess)
    else:
        logger.warning(
            "Tesseract OCR executable not found; scanned pages may fail OCR."
        )

    pdf_files = sorted(
        f
        for f in os.listdir(args.input_dir)
        if f.lower().endswith(".pdf")
        and not f.lower().startswith("analyzer-tensor-bom-challenge")
    )
    if not pdf_files:
        logger.warning("No PDF files found in %s", args.input_dir)
        return 0

    failures = 0
    for pdf_name in pdf_files:
        pdf_path = os.path.join(args.input_dir, pdf_name)
        try:
            process_pdf(pdf_path, args.output_dir, ocr_dpi=args.dpi)
        except Exception as exc:  # noqa: BLE001 - isolate file failures
            failures += 1
            logger.exception("Failed processing %s: %s", pdf_name, exc)

    return 1 if failures == len(pdf_files) else 0


if __name__ == "__main__":
    sys.exit(main())
