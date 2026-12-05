"""JSON output formatting and file writing."""

from __future__ import annotations

import json
import os
from typing import Any


def build_pdf_result(
    filename: str,
    page_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the top-level JSON structure for one PDF."""
    return {
        "file": filename,
        "pages": page_entries,
    }


def write_json_output(result: dict[str, Any], output_path: str) -> None:
    """Write formatted UTF-8 JSON output for one PDF."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
