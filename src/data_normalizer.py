"""Normalization utilities for extracted BOM fields and rows."""

from __future__ import annotations

import re
from typing import Any


NULL_TOKENS = {"", "-", "–", "—", "n/a", "na", "none", "null"}

DITTO_RE = re.compile(
    r"""^(?:["“”″']{1,2}|-\s*do\.?\s*-?|do\.?|ditto)$""",
    re.IGNORECASE,
)

DELETED_RE = re.compile(
    r"""^(?:\(?\s*(?:deleted|cancelled|canceled|omitted|not\s+used|unused)\s*\)?(?:\s+(?:at|in|on|per|rev)\b.*)?)$""",
    re.IGNORECASE,
)

DELETED_CONTAINS_RE = re.compile(
    r"""\b(?:deleted|cancelled|canceled|omitted|not\s+used|unused)\b""",
    re.IGNORECASE,
)

AR_TOKENS = {"AR", "A/R", "AS REQ", "AS REQD", "AS REQUIRED"}
REF_TOKENS = {"REF", "REF.", "REFERENCE"}

QTY_WITH_UNIT_RE = re.compile(
    r"""^\s*(\d+(?:[.,]\d+)?)\s*([A-Za-z][A-Za-z0-9./-]*)\s*$"""
)
PURE_NUMBER_RE = re.compile(r"""^\s*(\d+(?:[.,]\d+)?)\s*$""")

# Patterns typical of engineering part/drawing/standard numbers when stacked with a description
PART_CODE_LINE_RE = re.compile(
    r"""^(?:
        [A-Za-z]{1,6}[-/][A-Za-z0-9]{1,8}(?:[-/][A-Za-z0-9]{1,8})*  # e.g. MB-100, F-6565, KMW-200-001
        |\d{2,6}[-/]\d{2,6}(?:[-/][A-Za-z0-9]+)*                    # e.g. 4100-2000, 90-34132
        |(?:ISO|DIN|ASME|SAE|ANSI|BS|IS)\s+\d[\w.\-xX×/]*           # e.g. ISO 4017 M12x25
        |\d{4,5}-[A-Za-z0-9]+                                       # e.g. 6205-2RS
    )$""",
    re.VERBOSE | re.IGNORECASE,
)


def collapse_spaces(value: Any) -> str:
    """Collapse internal newlines and repeated spaces into single spaces."""
    if value is None:
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text

OCR_EDGE_JUNK = " |:;,_~*'\"“”‘’°—–-"
ANY_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def strip_ocr_junk(value: Any) -> str | None:
    """Trim border artifacts from both ends of an OCR'd cell, while preserving ditto marks."""
    text = collapse_spaces(value)
    if not text:
        return None
    if is_ditto(text):
        return text
    text = text.strip(OCR_EDGE_JUNK).strip()
    if text.endswith(".") and text.upper() not in {"DO.", "REF.", "NO."}:
        text = text.rstrip(".").strip()
    if not text:
        return None
    # Common OCR substitutions on engineering grades and diameter symbols
    text = re.sub(r"^\$(?=\d{3}[A-Za-z])", "S", text)
    text = re.sub(r"@(?=\d)", "Ø", text)
    return text or None


def clean_ocr_item(value: Any) -> str | None:
    """Item numbers are short ids like '7', '120' or 'K3': remove inner spaces and edge junk."""
    text = strip_ocr_junk(value)
    return text.replace(" ", "") if text else None


def clean_ocr_quantity(value: Any) -> str | None:
    """Reduce a noisy quantity cell to AR / REF / ditto / '1 SET' / a number; None if unusable."""
    text = strip_ocr_junk(value)
    if not text:
        return None
    if (
        is_ditto(text)
        or QTY_WITH_UNIT_RE.match(text)
        or text.upper() in AR_TOKENS | REF_TOKENS
    ):
        return text
    m = ANY_NUMBER_RE.search(text)
    return m.group(0) if m else None


def clean_nullable(value: Any) -> str | None:
    """Normalize text and convert empty/dash placeholders into None."""
    text = collapse_spaces(value)
    if text.lower() in NULL_TOKENS:
        return None
    return text


def is_ditto(value: Any) -> bool:
    """Return True if cell value represents a ditto mark referencing the row above."""
    text = collapse_spaces(value)
    return bool(text and DITTO_RE.match(text))


def is_deleted_row(
    item: str | None,
    part_number: str | None,
    description: str | None,
    material: str | None,
    quantity: Any,
    raw_cells: list[str] | None = None,
) -> bool:
    """Return True if the row represents a deleted, cancelled, omitted, or unused entry."""
    desc = collapse_spaces(description)
    part = clean_nullable(part_number)
    mat = clean_nullable(material)
    qty = clean_nullable(quantity)

    if desc and DELETED_RE.match(desc):
        return True

    # Handle merged/multi-cell deletion notices where part/material/qty are blank
    if part is None and mat is None and qty is None:
        joined = " ".join(collapse_spaces(c) for c in (raw_cells or []) if collapse_spaces(c))
        if (desc and DELETED_CONTAINS_RE.search(desc)) or (
            joined and DELETED_CONTAINS_RE.search(joined)
        ):
            return True

    # Sometimes a deleted row still has a REV note in remarks (e.g., "CANCELLED" + "REV 1")
    if desc and DELETED_CONTAINS_RE.search(desc) and part is None and qty is None:
        return True

    return False


def looks_like_part_code(line: str) -> bool:
    """Heuristic check for whether a single line looks like a part/drawing/standard code."""
    s = collapse_spaces(line)
    if not s or len(s) > 40:
        return False
    return bool(PART_CODE_LINE_RE.match(s))


def split_stacked_cell(
    raw_text: str,
    line_metadata: list[dict[str, Any]] | None = None,
    prefer_split: bool = False,
) -> tuple[str | None, str | None]:
    """Separate a stacked description/part_number cell into (description, part_number).

    Supports both span metadata (smaller/lighter sub-line) and pure text heuristics
    so it works on both vector PDFs and OCR output.
    """
    if not raw_text:
        return None, None

    lines = [collapse_spaces(ln) for ln in str(raw_text).splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        return None, None

    if len(lines) == 1:
        single = lines[0]
        if prefer_split and looks_like_part_code(single):
            return None, single
        # Check if a single OCR line merged "description PART-CODE" at the tail
        if prefer_split:
            tokens = single.split()
            if len(tokens) >= 2 and looks_like_part_code(tokens[-1]):
                return " ".join(tokens[:-1]), tokens[-1]
        return single, None

    # Use span metadata if available (e.g., smaller/gray font on bottom line)
    if line_metadata and len(line_metadata) >= 2:
        last_meta = line_metadata[-1]
        first_meta = line_metadata[0]
        last_text = collapse_spaces(last_meta.get("text", ""))
        size_smaller = (last_meta.get("size", 99) + 0.5) < first_meta.get("size", 0)
        color_lighter = last_meta.get("color", 0) != first_meta.get("color", 0)
        if last_text and (size_smaller or color_lighter) and looks_like_part_code(last_text):
            desc_text = " ".join(
                collapse_spaces(m.get("text", "")) for m in line_metadata[:-1]
            ).strip()
            return clean_nullable(desc_text), clean_nullable(last_text)

    # Pure text fallback: check if last line is a part code
    if looks_like_part_code(lines[-1]):
        desc_text = " ".join(lines[:-1]).strip()
        return clean_nullable(desc_text), clean_nullable(lines[-1])

    # Or if first line is a part code and rest is description
    if looks_like_part_code(lines[0]):
        desc_text = " ".join(lines[1:]).strip()
        return clean_nullable(desc_text), clean_nullable(lines[0])

    # Otherwise it is simply a wrapped multi-line description
    return clean_nullable(" ".join(lines)), None


def to_number(raw_val: Any) -> int | float | None:
    """Convert numeric text (supporting decimal commas) to int or float."""
    text = collapse_spaces(raw_val)
    if not text or text.lower() in NULL_TOKENS:
        return None
    m = PURE_NUMBER_RE.match(text)
    if not m:
        return None
    val = float(m.group(1).replace(",", "."))
    if val.is_integer():
        return int(val)
    return val


def normalize_quantity(
    raw_qty: Any, extra: dict[str, Any]
) -> int | float | str | None:
    """Normalize BOM quantity per challenge rules.

    - '-' or blank -> None
    - 'AR' variants -> 'AR'
    - 'REF' variants -> 'REF'
    - '2,5' -> 2.5
    - '1 SET' -> 1 and extra['unit'] = 'SET'
    """
    text = collapse_spaces(raw_qty)
    if not text or text.lower() in NULL_TOKENS:
        return None

    upper = text.upper()
    if upper in AR_TOKENS:
        return "AR"
    if upper in REF_TOKENS:
        return "REF"

    m_unit = QTY_WITH_UNIT_RE.match(text)
    if m_unit:
        num_str, unit_str = m_unit.group(1), m_unit.group(2).strip()
        u_upper = unit_str.upper()
        if u_upper in AR_TOKENS:
            return "AR"
        if u_upper in REF_TOKENS:
            return "REF"
        num_val = float(num_str.replace(",", "."))
        if "unit" not in extra or extra["unit"] is None:
            extra["unit"] = unit_str
        return int(num_val) if num_val.is_integer() else num_val

    m_num = PURE_NUMBER_RE.match(text)
    if m_num:
        num_val = float(m_num.group(1).replace(",", "."))
        return int(num_val) if num_val.is_integer() else num_val

    # Fallback: leading number followed by text
    m_lead = re.match(r"^\s*(\d+(?:[.,]\d+)?)\b(.*)$", text)
    if m_lead:
        num_val = float(m_lead.group(1).replace(",", "."))
        tail = m_lead.group(2).strip()
        if tail and ("unit" not in extra or extra["unit"] is None):
            extra["unit"] = tail
        return int(num_val) if num_val.is_integer() else num_val

    return text


def resolve_ditto_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace ditto marks in extracted rows using the previous row's value."""
    prev_row: dict[str, Any] | None = None
    for row in rows:
        if prev_row is not None:
            for field in ("part_number", "description", "material", "quantity"):
                val = row.get(field)
                if isinstance(val, str) and is_ditto(val):
                    row[field] = prev_row.get(field)
            extra = row.get("extra") or {}
            prev_extra = prev_row.get("extra") or {}
            for ek, ev in list(extra.items()):
                if isinstance(ev, str) and is_ditto(ev):
                    if ek in prev_extra:
                        extra[ek] = prev_extra[ek]
                    else:
                        del extra[ek]
        prev_row = row
    return rows
