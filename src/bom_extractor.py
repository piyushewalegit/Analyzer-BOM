"""BOM row extraction, column mapping, assembly number, and balloon cross-check."""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

from src.data_normalizer import (
    clean_nullable,
    collapse_spaces,
    is_deleted_row,
    normalize_quantity,
    resolve_ditto_rows,
    split_stacked_cell,
    to_number,
)
from src.pdf_reader import PageData, TextWord
from src.table_detector import (
    CandidateTable,
    find_header_row_index,
    map_header_role,
    normalize_header_token,
    score_header_row,
)

from src.data_normalizer import (
    clean_nullable, collapse_spaces, is_deleted_row, normalize_quantity,
    resolve_ditto_rows, split_stacked_cell, to_number,
    strip_ocr_junk, clean_ocr_item, clean_ocr_quantity,
)


BALLOON_TEXT_RE = re.compile(r"^(?:\d{1,4}|[A-Za-z]\d{1,3})$")
DWG_CODE_RE = re.compile(r"^(?=.*\d)[A-Za-z0-9]{2,8}(?:-[A-Za-z0-9]{1,8})+$")


def _extra_key_name(header_cell: str, role: str | None) -> str:
    """Convert an auxiliary column header into a standardized snake_case key."""
    if role in ("unit", "level", "weight_kg", "size", "remarks"):
        return role
    cleaned = normalize_header_token(header_cell)
    cleaned = re.sub(r"\[.*?\]|\(.*?\)", "", cleaned).strip()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return cleaned or "extra_col"


def _extract_rows_from_table(
    table: CandidateTable,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Extract normalized BOM row dicts from one CandidateTable.

    Returns (rows, mapped_roles).
    """
    header_idx, is_bottom_up = find_header_row_index(table.rows)
    if header_idx is None:
        return [], set()

    header_row = table.rows[header_idx]
    _, col_roles, _ = score_header_row(header_row)
    roles_set = set(col_roles.values())

    # Build column -> field/extra-key mapping
    col_map: dict[int, tuple[str, str]] = {}
    for idx, h_cell in enumerate(header_row):
        role = map_header_role(h_cell)
        if role in {
            "item",
            "quantity",
            "part_number",
            "description",
            "description_or_part",
            "material",
        }:
            col_map[idx] = ("core", role)
        else:
            if collapse_spaces(h_cell):
                col_map[idx] = ("extra", _extra_key_name(h_cell, role))

    if is_bottom_up:
        data_indices = list(range(header_idx - 1, -1, -1))
    else:
        data_indices = list(range(header_idx + 1, len(table.rows)))

    extracted: list[dict[str, Any]] = []
    has_part_col = "part_number" in roles_set
    is_ocr = table.source.startswith("ocr")

    for r_idx in data_indices:
        raw_row = table.rows[r_idx]
        raw_meta = table.cell_meta[r_idx] if table.cell_meta and r_idx < len(table.cell_meta) else None

        # Skip repeated header rows
        c_cnt, _, n_hits = score_header_row(raw_row)
        if c_cnt >= 2 and n_hits == 0 and [collapse_spaces(x).lower() for x in raw_row] == [
            collapse_spaces(x).lower() for x in header_row
        ]:
            continue

        raw_item: str | None = None
        raw_part: str | None = None
        raw_desc: str | None = None
        desc_meta: list[dict[str, Any]] | None = None
        raw_mat: str | None = None
        raw_qty: str | None = None
        stacked_col = False
        extra: dict[str, Any] = {}

        for c_idx, cell_val in enumerate(raw_row):
            if c_idx not in col_map:
                continue
            kind, key = col_map[c_idx]
            if kind == "core":
                if key == "item":
                    raw_item = cell_val
                elif key == "part_number":
                    raw_part = cell_val
                elif key == "description":
                    raw_desc = cell_val
                    if raw_meta and c_idx < len(raw_meta):
                        desc_meta = raw_meta[c_idx]
                elif key == "description_or_part":
                    raw_desc = cell_val
                    stacked_col = True
                    if raw_meta and c_idx < len(raw_meta):
                        desc_meta = raw_meta[c_idx]
                elif key == "material":
                    raw_mat = cell_val
                elif key == "quantity":
                    raw_qty = cell_val
            else:
                val = clean_nullable(cell_val)
                if val is None:
                    continue
                if key == "level":
                    num_v = to_number(val)
                    if num_v is not None:
                        extra["level"] = num_v
                elif key == "weight_kg":
                    num_v = to_number(val)
                    if num_v is not None:
                        extra["weight_kg"] = num_v
                else:
                    extra[key] = val

        # Handle merged/multi-column cells or wrapped description lines
        non_empty_cells = [collapse_spaces(c) for c in raw_row if collapse_spaces(c)]
        if not non_empty_cells:
            continue

        item_clean = clean_ocr_item(raw_item) if is_ocr else clean_nullable(raw_item)
        # Wrapped continuation line (no item, no qty, no part, only description text)
        if (
            item_clean is None
            and clean_nullable(raw_qty) is None
            and clean_nullable(raw_part) is None
            and clean_nullable(raw_mat) is None
            and extracted
        ):
            cont_text = clean_nullable(raw_desc) or (
                " ".join(non_empty_cells) if len(non_empty_cells) == 1 else None
            )
            if cont_text and not is_deleted_row(None, None, cont_text, None, None, raw_row):
                prev_desc = extracted[-1].get("description") or ""
                extracted[-1]["description"] = f"{prev_desc} {cont_text}".strip()
                continue

        # Handle merged row spanning multiple columns when description cell was empty
        if raw_desc is None or not collapse_spaces(raw_desc):
            # Look for text sitting in an unmapped or neighboring cell of a merged row
            other_texts = [
                collapse_spaces(raw_row[ci])
                for ci in range(len(raw_row))
                if collapse_spaces(raw_row[ci])
                and col_map.get(ci) != ("core", "item")
                and col_map.get(ci) != ("core", "quantity")
                and col_map.get(ci) != ("core", "material")
            ]
            if other_texts and clean_nullable(raw_qty) is None and clean_nullable(raw_mat) is None:
                raw_desc = " ".join(other_texts)

        # Split stacked description + part number cell if applicable
        if stacked_col or (not has_part_col and raw_desc and "\n" in raw_desc):
            desc_val, part_val = split_stacked_cell(
                raw_desc or "",
                line_metadata=desc_meta,
                prefer_split=stacked_col,
            )
            if part_val and not clean_nullable(raw_part):
                raw_part = part_val
        else:
            desc_val = clean_nullable(raw_desc)

        part_val = strip_ocr_junk(raw_part) if is_ocr else clean_nullable(raw_part)
        mat_val = clean_nullable(raw_mat)
        if is_ocr:
            raw_qty = clean_ocr_quantity(raw_qty)
        qty_val = normalize_quantity(raw_qty, extra)
        # Exclude deleted / cancelled / omitted / unused rows
        if is_deleted_row(item_clean, part_val, desc_val, mat_val, qty_val, raw_row):
            continue

        # Skip rows that lack an item number AND have almost no structured data
        if item_clean is None and part_val is None and qty_val is None:
            continue

        extracted.append(
            {
                "item": item_clean if item_clean is not None else "",
                "part_number": part_val,
                "description": desc_val,
                "material": mat_val,
                "quantity": qty_val,
                "extra": extra,
            }
        )

    resolve_ditto_rows(extracted)
    return extracted, roles_set


def _parse_int_item(item: str) -> int | None:
    s = collapse_spaces(item)
    return int(s) if s.isdigit() else None


def _should_merge_tables(
    prev_tbl: CandidateTable,
    prev_rows: list[dict[str, Any]],
    prev_roles: set[str],
    curr_tbl: CandidateTable,
    curr_rows: list[dict[str, Any]],
    curr_roles: set[str],
) -> int:
    """Decide whether two BOM tables on the same page are continuations of one BOM.

    Returns:
      0  -> do not merge
      1  -> merge curr_rows after prev_rows
     -1  -> merge curr_rows before prev_rows
    """
    if not prev_rows or not curr_rows:
        return 0

    curr_title = collapse_spaces(curr_tbl.title).lower()
    prev_title = collapse_spaces(prev_tbl.title).lower()
    if "cont" in curr_title:
        return 1
    if "cont" in prev_title:
        return -1

    # Do not merge if either table has a distinct sub-assembly / kit title (e.g. "fixing kit ...")
    for ttl in (curr_title, prev_title):
        if ttl and "parts" not in ttl and "bom" not in ttl and "bill of materials" not in ttl:
            return 0

    if prev_roles != curr_roles:
        return 0

    prev_first = _parse_int_item(str(prev_rows[0].get("item", "")))
    prev_last = _parse_int_item(str(prev_rows[-1].get("item", "")))
    curr_first = _parse_int_item(str(curr_rows[0].get("item", "")))
    curr_last = _parse_int_item(str(curr_rows[-1].get("item", "")))
    if (
        prev_first is not None
        and prev_last is not None
        and curr_first is not None
        and curr_last is not None
    ):
        if curr_first > prev_last:
            return 1
        if prev_first > curr_last:
            return -1

    return 0


def extract_assembly_number(
    page_data: PageData,
    words: list[TextWord],
) -> str | None:
    """Extract the drawing/assembly number from the sheet's title block or list banner."""
    if not words:
        return None

    # 1. Check A4/list sheet banner near top ("PARTS LIST for 4100-0000 ...")
    top_words = [w for w in words if w.y0 < 0.16 * page_data.height]
    top_text = " ".join(w.text for w in sorted(top_words, key=lambda w: (w.y0, w.x0)))
    m_for = re.search(r"\bfor\s+([A-Za-z0-9]{2,8}(?:-[A-Za-z0-9]{1,8})+)\b", top_text, re.I)

    # 2. Search bottom-right title block region
    tb_words = [
        w
        for w in words
        if w.y0 >= 0.74 * page_data.height and w.x0 >= 0.30 * page_data.width
    ]
    # Look for "DRAWING NO" or "DWG NO" label
    labels = [
        w
        for w in tb_words
        if any(k in w.text.upper() for k in ("DRAWING", "DWG"))
    ]
    for lbl in labels:
        # Check neighboring words on same line for "NO" / "NO."
        same_line = [
            w
            for w in tb_words
            if abs(w.y0 - lbl.y0) <= 6.0 and w.x0 >= lbl.x0 - 4.0 and w.x0 <= lbl.x1 + 55.0
        ]
        line_str = " ".join(w.text.upper() for w in sorted(same_line, key=lambda w: w.x0))
        if "NO" not in line_str:
            continue

        lx0 = min(w.x0 for w in same_line)
        lx1 = max(w.x1 for w in same_line)
        ly1 = max(w.y1 for w in same_line)

        # Value usually sits just below the label in the same cell box
        below = [
            w
            for w in tb_words
            if ly1 - 2.0 <= w.y0 <= ly1 + 48.0
            and w.x0 >= lx0 - 20.0
            and w.x1 <= lx1 + 110.0
            and DWG_CODE_RE.match(w.text.strip())
        ]
        if below:
            # Prefer largest font size or closest below
            best = max(below, key=lambda w: (w.font_size, -w.y0))
            return best.text.strip()

        # Or immediately to the right
        right = [
            w
            for w in tb_words
            if abs(w.y0 - lbl.y0) <= 10.0
            and w.x0 > lx1
            and DWG_CODE_RE.match(w.text.strip())
        ]
        if right:
            return min(right, key=lambda w: w.x0).text.strip()

    if m_for:
        return m_for.group(1).strip()

    # Fallback: largest font drawing code in bottom-right title block
    tb_codes = [
        w
        for w in tb_words
        if w.x0 >= 0.55 * page_data.width
        and w.y0 >= 0.85 * page_data.height
        and DWG_CODE_RE.match(w.text.strip())
        and not re.match(r"^\d{2,4}[-/]\d{2}[-/]\d{2,4}$", w.text.strip())  # skip dates
    ]
    if tb_codes:
        best = max(tb_codes, key=lambda w: w.font_size)
        return best.text.strip()

    return None


def _detect_scanned_circles_pt(
    page_data: PageData,
    dpi: int = 200,
) -> list[tuple[float, float, float]]:
    """Detect circular balloons on a scanned page via OpenCV contour circularity."""
    bgr = page_data.get_image(dpi=dpi)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(inv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    scale = 72.0 / dpi
    circles: list[tuple[float, float, float]] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 150 or area > 12000:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 16 or h < 16 or w > 120 or h > 120:
            continue
        if abs(w - h) > 0.25 * max(w, h):
            continue
        perim = cv2.arcLength(cnt, True)
        if perim <= 0:
            continue
        circularity = 4.0 * np.pi * area / (perim * perim)
        if circularity >= 0.72:
            cx = (x + 0.5 * w) * scale
            cy = (y + 0.5 * h) * scale
            r = 0.25 * (w + h) * scale
            circles.append((cx, cy, r))

    return circles


def compute_balloon_check(
    page_data: PageData,
    words: list[TextWord],
    bom_tables: list[CandidateTable],
    extracted_boms: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """Compare numbered drawing balloons against extracted BOM item numbers."""
    bom_items_ordered: list[str] = []
    seen_bom: set[str] = set()
    for bom in extracted_boms:
        for r in bom.get("rows", []):
            it = collapse_spaces(r.get("item", ""))
            if it and it.upper() not in seen_bom:
                seen_bom.add(it.upper())
                bom_items_ordered.append(it)

    # Exclude outer sheet border grid, title block, and detected BOM table boxes
    margin_x = 0.045 * page_data.width
    margin_y = 0.045 * page_data.height
    excl_boxes = [t.bbox for t in bom_tables] + [
        (0.45 * page_data.width, 0.78 * page_data.height, page_data.width, page_data.height)
    ]

    def in_excluded(cx: float, cy: float) -> bool:
        if cx < margin_x or cx > page_data.width - margin_x:
            return True
        if cy < margin_y or cy > page_data.height - margin_y:
            return True
        for x0, y0, x1, y1 in excl_boxes:
            if x0 - 4.0 <= cx <= x1 + 4.0 and y0 - 4.0 <= cy <= y1 + 4.0:
                return True
        return False

    circles = (
        _detect_scanned_circles_pt(page_data)
        if page_data.is_scanned
        else page_data.circles
    )

    balloon_items_ordered: list[str] = []
    seen_bal: set[str] = set()

    for cx, cy, r in circles:
        if in_excluded(cx, cy):
            continue
        inside = [
            w
            for w in words
            if (cx - r * 1.05) <= 0.5 * (w.x0 + w.x1) <= (cx + r * 1.05)
            and (cy - r * 1.05) <= 0.5 * (w.y0 + w.y1) <= (cy + r * 1.05)
        ]
        if not inside:
            continue
        txt = "".join(w.text.strip() for w in sorted(inside, key=lambda w: w.x0))
        if BALLOON_TEXT_RE.match(txt) and txt.upper() not in seen_bal:
            seen_bal.add(txt.upper())
            balloon_items_ordered.append(txt)

    rows_without_balloon = [
        it for it in bom_items_ordered if it.upper() not in seen_bal
    ]
    balloons_without_row = [
        b for b in balloon_items_ordered if b.upper() not in seen_bom
    ]
    return {
        "rows_without_balloon": rows_without_balloon,
        "balloons_without_row": balloons_without_row,
    }


def extract_page_boms(
    page_data: PageData,
    bom_tables: list[CandidateTable],
    words: list[TextWord],
) -> tuple[list[dict[str, Any]], dict[str, list[str]] | None]:
    """Extract all BOM structures and optional balloon_check for a single page."""
    if not bom_tables:
        return [], None

    # Sort tables logically (left-to-right, top-to-bottom)
    sorted_tables = sorted(bom_tables, key=lambda t: (round(t.bbox[1] / 40.0), t.bbox[0]))
    sheet_assembly = extract_assembly_number(page_data, words)

    grouped_boms: list[tuple[CandidateTable, list[dict[str, Any]], set[str]]] = []

    for tbl in sorted_tables:
        rows, roles = _extract_rows_from_table(tbl)
        if not rows:
            continue
        merged = False
        for prev_tbl, prev_rows, prev_roles in grouped_boms:
            direction = _should_merge_tables(
                prev_tbl, prev_rows, prev_roles, tbl, rows, roles
            )
            if direction == 1:
                prev_rows.extend(rows)
                merged = True
                break
            if direction == -1:
                prev_rows[:0] = rows
                merged = True
                break
        if not merged:
            grouped_boms.append((tbl, rows, roles))

    boms_out: list[dict[str, Any]] = []
    for tbl, rows, _ in grouped_boms:
        # Resolve ditto marks again across merged continuation tables (e.g. Set 4 p1 items 13-14)
        resolve_ditto_rows(rows)
        # Check if table title carries a specific kit/assembly code (e.g. "fixing kit MB-290")
        asm = sheet_assembly
        if tbl.title:
            m_kit = re.search(r"\b([A-Za-z0-9]{2,8}(?:-[A-Za-z0-9]{1,8})+)\b", tbl.title)
            if m_kit:
                asm = m_kit.group(1).strip()

        bom_entry: dict[str, Any] = {}
        if asm:
            bom_entry["assembly"] = asm
        bom_entry["rows"] = rows
        boms_out.append(bom_entry)

    if not boms_out:
        return [], None

    balloon_check = compute_balloon_check(page_data, words, sorted_tables, boms_out)
    return boms_out, balloon_check
