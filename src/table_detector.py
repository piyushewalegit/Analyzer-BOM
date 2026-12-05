"""Table detection and BOM vs non-BOM classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pdfplumber

from src.data_normalizer import collapse_spaces
from src.ocr_processor import (
    detect_ruled_grids_in_image,
    extract_grid_cells_ocr,
    ocr_page_words,
    ocr_table_header_preview,
    preprocess_image,
)
from src.pdf_reader import PageData, TextWord


@dataclass
class CandidateTable:
    """Detected table structure with normalized cell grid and metadata."""

    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1) in PDF pt
    rows: list[list[str]]
    source: str  # vector_ruled | vector_borderless | ocr_ruled | ocr_borderless
    title: str = ""
    cell_meta: list[list[list[dict[str, Any]]]] | None = None
    grid_info: dict[str, Any] | None = None


HEADER_SYNONYMS: dict[str, set[str]] = {
    "item": {
        "item",
        "item no",
        "item no.",
        "item #",
        "find no",
        "find no.",
        "pos",
        "pos.",
        "s.no",
        "s.no.",
        "s no",
        "sno",
        "no",
        "no.",
        "sr no",
        "sr. no.",
        "part item",
        "ref no",
        "ref.",
        "#",
    },
    "quantity": {
        "qty",
        "qty.",
        "qty reqd",
        "qty. reqd",
        "qty req",
        "quantity",
        "reqd",
        "req'd",
        "q'ty",
        "count",
    },
    "part_number": {
        "part no",
        "part no.",
        "part number",
        "part #",
        "part or identifying no",
        "part or identifying no.",
        "identifying no",
        "article no",
        "article no.",
        "drg no",
        "drg. no.",
        "drg no.",
        "drawing no",
        "drawing no.",
        "dwg no",
        "dwg no.",
        "dwg. no.",
        "p/n",
        "pn",
        "part id",
        "code",
        "item code",
    },
    "description": {
        "description",
        "nomenclature",
        "nomenclature or description",
        "designation",
        "part name",
        "name",
        "desc",
        "desc.",
        "item description",
        "part description",
    },
    "description_or_part": {
        "description / part no",
        "description / part no.",
        "description/part no",
        "description/part no.",
        "part / description",
    },
    "material": {
        "material",
        "matl",
        "matl.",
        "matl / spec",
        "matl/spec",
        "matl / spec.",
        "mat",
        "mat.",
        "spec",
        "specification",
        "material / spec",
        "grade",
    },
    "unit": {"unit", "units", "uom", "u/m"},
    "level": {"lvl", "level", "lev"},
    "weight_kg": {
        "weight [kg]",
        "weight (kg)",
        "weight kg",
        "mass [kg]",
        "mass (kg)",
        "wt [kg]",
        "weight",
        "wt",
    },
    "size": {"size", "dimensions", "dim", "dim."},
    "remarks": {"remarks", "remark", "notes", "note", "comment", "comments"},
}

NON_BOM_TITLE_KEYWORDS = (
    "revision",
    "revisions",
    "drawing list",
    "hole table",
    "weld table",
    "tolerance",
    "unless otherwise specified",
)

NON_BOM_HEADER_CELLS = {
    "rev",
    "rev.",
    "zone",
    "date",
    "appd",
    "approved",
    "sign",
    "by",
    "change",
    "hole",
    "weld",
    "depth",
    "length",
    "sheet",
    "drawn",
    "checked",
    "scale",
    "format",
    "finish",
    "surface",
}


def normalize_header_token(text: str) -> str:
    """Normalize a table header cell for flexible dictionary matching."""
    s = collapse_spaces(text).lower()
    s = re.sub(r"\s*/\s*", " / ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip("_.,;:|'\"`~ ")
    return s


def map_header_role(cell_text: str) -> str | None:
    """Map a single header cell string to a canonical column role or None."""
    norm = normalize_header_token(cell_text)
    if not norm:
        return None
    stripped = norm.rstrip(".:")

    for role, synonyms in HEADER_SYNONYMS.items():
        if norm in synonyms or stripped in synonyms:
            return role

    if "descript" in norm and "part" in norm:
        return "description_or_part"
    if "part" in norm and "identifying" in norm:
        return "part_number"
    if "nomenclature" in norm or "designation" in norm or "descript" in norm:
        return "description"
    if "part name" in norm:
        return "description"
    if ("part" in norm and "no" in norm) or ("article" in norm and "no" in norm):
        return "part_number"
    if "drg" in norm or "drawing no" in norm or "dwg no" in norm:
        return "part_number"
    if "matl" in norm or "material" in norm:
        return "material"
    if "weight" in norm and "kg" in norm:
        return "weight_kg"
    if "qty" in norm or "quantity" in norm:
        return "quantity"
    if "find no" in norm or "s.no" in norm or "s no" in norm or "sno" in norm or stripped == "pos":
        return "item"
    return None


def score_header_row(row: list[str]) -> tuple[int, dict[int, str], int]:
    """Score a candidate header row: (bom_role_count, col_to_role, negative_hits)."""
    col_roles: dict[int, str] = {}
    neg_hits = 0
    for idx, cell in enumerate(row):
        norm = normalize_header_token(cell)
        if not norm:
            continue
        if norm.rstrip(".:") in NON_BOM_HEADER_CELLS:
            neg_hits += 1
        role = map_header_role(cell)
        if role is not None:
            col_roles[idx] = role

    core_roles = {
        r
        for r in col_roles.values()
        if r
        in {
            "item",
            "quantity",
            "part_number",
            "description",
            "description_or_part",
            "material",
        }
    }
    return len(core_roles), col_roles, neg_hits


def find_header_row_index(rows: list[list[str]]) -> tuple[int | None, bool]:
    """Identify the header row index and whether the table reads bottom-up."""
    if len(rows) < 2:
        return None, False

    best_idx: int | None = None
    best_score = -1
    best_bottom = False

    for idx in range(len(rows)):
        core_cnt, col_roles, neg_hits = score_header_row(rows[idx])
        if core_cnt < 2 or neg_hits >= 2:
            continue
        roles_set = set(col_roles.values())
        if "item" not in roles_set and "quantity" not in roles_set:
            continue
        if not (roles_set & {"description", "description_or_part", "part_number"}):
            continue

        above_cnt = idx
        below_cnt = len(rows) - 1 - idx
        is_bottom = False
        if below_cnt == 0:
            is_bottom = True
        elif above_cnt > 0:
            item_cols = [c for c, r in col_roles.items() if r == "item"]
            qty_cols = [c for c, r in col_roles.items() if r == "quantity"]
            check_cols = item_cols or qty_cols

            def count_item_like(sub_rows: list[list[str]]) -> int:
                cnt = 0
                for sr in sub_rows:
                    for c in check_cols:
                        if c < len(sr):
                            tok = collapse_spaces(sr[c]).upper()
                            if re.match(r"^(?:\d{1,4}|[A-Z]\d{1,3}|AR|REF)$", tok):
                                cnt += 1
                                break
                return cnt

            above_hits = count_item_like(rows[:idx])
            below_hits = count_item_like(rows[idx + 1 :])
            below_text = " ".join(
                collapse_spaces(c).lower() for r in rows[idx + 1 :] for c in r if c
            )
            if above_hits > below_hits or any(
                k in below_text
                for k in ("kestrel", "drawn", "checked", "approved", "drawing no")
            ):
                is_bottom = True

        pos_bonus = 2 if idx in (0, 1, len(rows) - 1) else 0
        score = core_cnt * 10 + len(col_roles) + pos_bonus - neg_hits * 8
        if score > best_score:
            best_score = score
            best_idx = idx
            best_bottom = is_bottom

    return best_idx, best_bottom


def is_bom_table(table: CandidateTable) -> bool:
    """Return True if CandidateTable is a genuine BOM / parts list rather than a distractor."""
    title_low = collapse_spaces(table.title).lower()
    for bad in NON_BOM_TITLE_KEYWORDS:
        if bad in title_low:
            return False

    if table.rows:
        row0_joined = " ".join(collapse_spaces(c) for c in table.rows[0] if c).lower()
        for bad in NON_BOM_TITLE_KEYWORDS:
            if bad in row0_joined:
                return False
        if "kestrel machine works" in row0_joined or (
            "drawn" in row0_joined and "checked" in row0_joined
        ):
            return False

    header_idx, _ = find_header_row_index(table.rows)
    if header_idx is None:
        return False

    header_row = table.rows[header_idx]
    core_cnt, col_roles, neg_hits = score_header_row(header_row)
    roles_set = set(col_roles.values())

    hdr_tokens = {normalize_header_token(c).rstrip(".:") for c in header_row if c}
    if {"x", "y"} <= hdr_tokens or "depth" in hdr_tokens or "weld" in hdr_tokens:
        return False
    if "sheet" in hdr_tokens and "rev" in hdr_tokens and "quantity" not in roles_set:
        return False
    if "date" in hdr_tokens and ("rev" in hdr_tokens or "change" in hdr_tokens):
        return False

    has_item_or_qty = "item" in roles_set or "quantity" in roles_set
    has_desc_or_part = bool(
        roles_set & {"description", "description_or_part", "part_number"}
    )
    if not (has_item_or_qty and has_desc_or_part and core_cnt >= 2 and neg_hits == 0):
        return False

    data_rows = (
        table.rows[:header_idx]
        if header_idx == len(table.rows) - 1
        else table.rows[header_idx + 1 :]
    )
    if not any(any(collapse_spaces(c) for c in r) for r in data_rows):
        return False

    return True


def _words_in_bbox(
    words: list[TextWord],
    bbox: tuple[float, float, float, float],
    pad: float = 0.0,
) -> list[TextWord]:
    """Return words whose center lies inside bbox (adjusted by pad)."""
    x0, y0, x1, y1 = bbox
    out = []
    for w in words:
        cx = 0.5 * (w.x0 + w.x1)
        cy = 0.5 * (w.y0 + w.y1)
        if x0 - pad <= cx <= x1 + pad and y0 - pad <= cy <= y1 + pad:
            out.append(w)
    return out


def _group_words_into_lines(
    words: list[TextWord], y_tol: float = 3.5
) -> list[list[TextWord]]:
    """Cluster words into horizontal lines ordered top-to-bottom, left-to-right."""
    if not words:
        return []
    sorted_w = sorted(words, key=lambda w: (0.5 * (w.y0 + w.y1), w.x0))
    lines: list[list[TextWord]] = []
    for w in sorted_w:
        cy = 0.5 * (w.y0 + w.y1)
        if not lines:
            lines.append([w])
            continue
        prev_cy = sum(0.5 * (pw.y0 + pw.y1) for pw in lines[-1]) / len(lines[-1])
        if abs(cy - prev_cy) <= y_tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    for ln in lines:
        ln.sort(key=lambda w: w.x0)
    return lines


def _cell_text_and_meta_from_words(
    words: list[TextWord],
) -> tuple[str, list[dict[str, Any]]]:
    """Build multi-line text and per-line typography metadata for words in one cell."""
    if not words:
        return "", []
    lines = _group_words_into_lines(words, y_tol=3.0)
    line_strs: list[str] = []
    meta: list[dict[str, Any]] = []
    for ln in lines:
        txt = " ".join(w.text for w in ln).strip()
        if not txt:
            continue
        avg_size = sum(w.font_size for w in ln) / len(ln)
        colors = [w.color for w in ln]
        dom_color = max(set(colors), key=colors.count)
        line_strs.append(txt)
        meta.append({"text": txt, "size": avg_size, "color": dom_color})
    return "\n".join(line_strs), meta


def _nearby_title_above(
    words: list[TextWord],
    bbox: tuple[float, float, float, float],
    max_dist: float = 42.0,
) -> str:
    """Look just above a table bounding box for a textual table title banner."""
    x0, y0, x1, _ = bbox
    cand = [
        w
        for w in words
        if (y0 - max_dist) <= 0.5 * (w.y0 + w.y1) < (y0 - 1.0)
        and w.x1 >= x0 - 10.0
        and w.x0 <= x1 + 10.0
    ]
    if not cand:
        return ""
    lines = _group_words_into_lines(cand, y_tol=3.5)
    tail = lines[-2:]
    text_lines = []
    for ln in tail:
        s = " ".join(w.text for w in ln).strip()
        if any(ch.isalpha() for ch in s):
            text_lines.append(s)
    return " ".join(text_lines).strip()


def _get_inner_frame(page_data: PageData) -> tuple[float, float, float, float]:
    """Determine the inner sheet drawing frame excluding outer grid references."""
    if page_data.inner_frame is not None:
        return page_data.inner_frame
    long_h = [ln for ln in page_data.h_lines if (ln[2] - ln[0]) >= 0.72 * page_data.width]
    long_v = [ln for ln in page_data.v_lines if (ln[3] - ln[1]) >= 0.72 * page_data.height]
    if len(long_h) >= 2 and len(long_v) >= 2:
        fx0 = min(ln[0] for ln in long_v)
        fx1 = max(ln[0] for ln in long_v)
        fy0 = min(ln[1] for ln in long_h)
        fy1 = max(ln[1] for ln in long_h)
        if (fx1 - fx0) >= 0.72 * page_data.width and (fy1 - fy0) >= 0.72 * page_data.height:
            return (fx0, fy0, fx1, fy1)
    # Fallback for borderless A4 list sheets or scans without vector frame
    return (
        0.042 * page_data.width,
        0.028 * page_data.height,
        0.972 * page_data.width,
        0.972 * page_data.height,
    )


def _merge_collinear_h(
    h_lines: list[tuple[float, float, float, float]],
    y_tol: float = 1.5,
    x_gap: float = 2.5,
    wall_xs: list[tuple[float, float, float]] | None = None,
) -> list[tuple[float, float, float]]:
    """Merge collinear horizontal segments into (x0, x1, y), without bridging tall table walls."""
    if not h_lines:
        return []
    sorted_h = sorted(h_lines, key=lambda l: (l[1], l[0]))
    groups: list[list[tuple[float, float, float]]] = []
    for x0, y0, x1, _ in sorted_h:
        if not groups or abs(y0 - groups[-1][0][2]) > y_tol:
            groups.append([(x0, x1, y0)])
        else:
            groups[-1].append((x0, x1, y0))

    merged: list[tuple[float, float, float]] = []
    for grp in groups:
        grp.sort(key=lambda s: s[0])
        cur_x0, cur_x1, y_sum = grp[0]
        cnt = 1
        for x0, x1, y in grp[1:]:
            blocked_by_wall = False
            if wall_xs and abs(x0 - cur_x1) <= x_gap and x0 > cur_x0 + 2.0:
                ym = y_sum / cnt
                for wx, wy0, wy1 in wall_xs:
                    if abs(wx - cur_x1) <= 2.5 and wy0 - 2.0 <= ym <= wy1 + 2.0 and (wy1 - wy0) >= 80.0:
                        blocked_by_wall = True
                        break
            if x0 <= cur_x1 + x_gap and not blocked_by_wall:
                cur_x1 = max(cur_x1, x1)
                y_sum += y
                cnt += 1
            else:
                merged.append((cur_x0, cur_x1, y_sum / cnt))
                cur_x0, cur_x1, y_sum, cnt = x0, x1, y, 1
        merged.append((cur_x0, cur_x1, y_sum / cnt))
    return merged


def _merge_collinear_v(
    v_lines: list[tuple[float, float, float, float]],
    x_tol: float = 1.5,
    y_gap: float = 2.5,
) -> list[tuple[float, float, float]]:
    """Merge collinear vertical segments into (x, y0, y1)."""
    if not v_lines:
        return []
    sorted_v = sorted(v_lines, key=lambda l: (l[0], l[1]))
    groups: list[list[tuple[float, float, float]]] = []
    for x0, y0, _, y1 in sorted_v:
        if not groups or abs(x0 - groups[-1][0][0]) > x_tol:
            groups.append([(x0, y0, y1)])
        else:
            groups[-1].append((x0, y0, y1))

    merged: list[tuple[float, float, float]] = []
    for grp in groups:
        grp.sort(key=lambda s: s[1])
        x_sum, cur_y0, cur_y1 = grp[0]
        cnt = 1
        for x, y0, y1 in grp[1:]:
            if y0 <= cur_y1 + y_gap:
                cur_y1 = max(cur_y1, y1)
                x_sum += x
                cnt += 1
            else:
                merged.append((x_sum / cnt, cur_y0, cur_y1))
                x_sum, cur_y0, cur_y1, cnt = x, y0, y1, 1
        merged.append((x_sum / cnt, cur_y0, cur_y1))
    return merged


def _cluster_floats(vals: list[float], tol: float = 3.0) -> list[float]:
    """Deduplicate sorted floats within tol by averaging each cluster."""
    if not vals:
        return []
    s = sorted(vals)
    clusters: list[list[float]] = [[s[0]]]
    for v in s[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [sum(c) / len(c) for c in clusters]


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    min_cover: float = 0.35,
) -> bool:
    """Return True if rectangle a and b overlap significantly."""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return (inter / min(area_a, area_b)) >= min_cover


def _detect_vector_lattice_tables(
    page_data: PageData,
) -> tuple[list[CandidateTable], list[tuple[float, float, float, float]]]:
    """Detect ruled rectangular tables from PyMuPDF line segments without outer-frame merging.

    Returns (all_tables, all_bboxes).
    """
    # Clip lines to the inner drawing frame so outer zone ticks (A..F, 1..8) never merge onto rows
    if page_data.inner_frame is not None:
        fx0, fy0, fx1, fy1 = page_data.inner_frame
        clipped_h = []
        for x0, y0, x1, y1 in page_data.h_lines:
            if fy0 - 1.5 <= y0 <= fy1 + 1.5:
                cx0, cx1 = max(x0, fx0), min(x1, fx1)
                if cx1 - cx0 >= 4.0:
                    clipped_h.append((cx0, y0, cx1, y1))
        clipped_v = []
        for x0, y0, x1, y1 in page_data.v_lines:
            if fx0 - 1.5 <= x0 <= fx1 + 1.5:
                cy0, cy1 = max(y0, fy0), min(y1, fy1)
                if cy1 - cy0 >= 4.0:
                    clipped_v.append((x0, cy0, x1, cy1))
    else:
        clipped_h = page_data.h_lines
        clipped_v = page_data.v_lines

    v_all = _merge_collinear_v(clipped_v)
    h_all = _merge_collinear_h(clipped_h, wall_xs=v_all)

    # Filter out full-sheet outer frame lines
    h_local = [h for h in h_all if 45.0 <= (h[1] - h[0]) < 0.75 * page_data.width]
    v_local = [v for v in v_all if 12.0 <= (v[2] - v[1]) < 0.75 * page_data.height]

    if not h_local or not v_local:
        return [], []

    # Group horizontal lines by matching (x0, x1) span within ±5 pt
    span_groups: list[list[tuple[float, float, float]]] = []
    for h in sorted(h_local, key=lambda s: (s[0], s[1], s[2])):
        hx0, hx1, _ = h
        placed = False
        for grp in span_groups:
            gx0 = sum(s[0] for s in grp) / len(grp)
            gx1 = sum(s[1] for s in grp) / len(grp)
            if abs(hx0 - gx0) <= 5.0 and abs(hx1 - gx1) <= 5.0:
                grp.append(h)
                placed = True
                break
        if not placed:
            span_groups.append([h])

    tables_out: list[CandidateTable] = []
    all_bboxes: list[tuple[float, float, float, float]] = []

    for grp in span_groups:
        if len(grp) < 2:
            continue
        grp.sort(key=lambda s: s[2])
        tx0 = min(s[0] for s in grp)
        tx1 = max(s[1] for s in grp)
        y_vals = _cluster_floats([s[2] for s in grp], tol=2.5)
        if len(y_vals) < 2:
            continue

        # Find vertical lines inside [tx0 - 3, tx1 + 3]
        cand_v = [v for v in v_local if tx0 - 3.0 <= v[0] <= tx1 + 3.0]
        if len(cand_v) < 2:
            continue

        # Split vertically only when column structure genuinely changes (e.g. BOM vs title block)
        # while keeping rows with merged cells (which still share >= 3 continuous dividers) together.
        def row_v_xs(ya: float, yb: float) -> list[float]:
            ym = 0.5 * (ya + yb)
            xs = [
                v[0]
                for v in cand_v
                if v[1] - 2.0 <= ym <= v[2] + 2.0
                and (min(yb, v[2]) - max(ya, v[1])) >= 0.6 * max(1.0, yb - ya)
            ]
            return _cluster_floats(xs, tol=3.5)

        def shared_x_count(xs_a: list[float], xs_b: list[float], tol: float = 5.0) -> int:
            return sum(1 for a in xs_a if any(abs(a - b) <= tol for b in xs_b))

        sub_ranges: list[list[float]] = [[y_vals[0], y_vals[1]]]
        prev_xs = row_v_xs(y_vals[0], y_vals[1])

        for yi in range(1, len(y_vals) - 1):
            ya, yb = y_vals[yi], y_vals[yi + 1]
            curr_xs = row_v_xs(ya, yb)
            gap_ok = (yb - ya) <= 95.0
            shared = shared_x_count(prev_xs, curr_xs)
            # Also verify >= 3 vertical lines actually cross continuously through ya
            crossing_ya = [
                v[0]
                for v in cand_v
                if v[1] <= ya - 4.0 and v[2] >= ya + 4.0
            ]
            cont_count = len(_cluster_floats(crossing_ya, tol=3.5))
            if gap_ok and len(curr_xs) >= 3 and shared >= 3 and cont_count >= 3:
                sub_ranges[-1].append(yb)
                # Keep the richer column divider set (e.g. header/data columns before merged rows)
                if len(curr_xs) > len(prev_xs):
                    prev_xs = curr_xs
            else:
                sub_ranges.append([ya, yb])
                prev_xs = curr_xs

        for sub_y in sub_ranges:
            if len(sub_y) < 2:
                continue
            ya, yb = sub_y[0], sub_y[-1]
            span_h = max(1.0, yb - ya)
            # Primary vertical dividers spanning most of the table
            primary_v = [
                v
                for v in cand_v
                if (min(yb + 25.0, v[2]) - max(ya - 25.0, v[1])) >= 0.50 * span_h
            ]
            if len(primary_v) < 3:
                continue
            # Also include column dividers present in the header/main rows (handles merged cells)
            partial_v = [
                v
                for v in cand_v
                if v[1] >= ya - 5.0
                and v[2] <= yb + 5.0
                and (min(yb, v[2]) - max(ya, v[1])) >= 10.0
            ]
            matching_v = primary_v + [
                v for v in partial_v if (v[2] - v[1]) >= 0.12 * span_h or (v[2] - v[1]) >= 14.0
            ]

            # Extend top/bottom y_lines if vertical dividers reach the sheet frame (e.g. Set 1 p7/p14)
            v_top = min(v[1] for v in matching_v)
            v_bot = max(v[2] for v in matching_v)
            y_lines = list(sub_y)
            if y_lines[0] - v_top >= 8.0 and y_lines[0] - v_top <= 45.0:
                y_lines.insert(0, v_top)
            if v_bot - y_lines[-1] >= 8.0 and v_bot - y_lines[-1] <= 45.0:
                y_lines.append(v_bot)

            if len(y_lines) < 3:
                continue

            x_lines = _cluster_floats(
                [tx0, tx1] + [v[0] for v in matching_v], tol=3.0
            )
            if len(x_lines) < 3:
                continue

            bbox = (x_lines[0], y_lines[0], x_lines[-1], y_lines[-1])
            all_bboxes.append(bbox)

            grid_rows: list[list[str]] = []
            grid_meta: list[list[list[dict[str, Any]]]] = []
            for r in range(len(y_lines) - 1):
                ry0, ry1 = y_lines[r], y_lines[r + 1]
                if ry1 - ry0 < 4.0:
                    continue
                row_txt: list[str] = []
                row_m: list[list[dict[str, Any]]] = []
                for c in range(len(x_lines) - 1):
                    cx0, cx1 = x_lines[c], x_lines[c + 1]
                    if cx1 - cx0 < 4.0:
                        continue
                    # Strict interior lookup (-0.4 pt) prevents adjacent border/title bleed
                    cw = _words_in_bbox(page_data.words, (cx0, ry0, cx1, ry1), pad=-0.4)
                    txt, meta = _cell_text_and_meta_from_words(cw)
                    row_txt.append(txt)
                    row_m.append(meta)
                if any(c.strip() for c in row_txt):
                    grid_rows.append(row_txt)
                    grid_meta.append(row_m)

            if len(grid_rows) < 2:
                continue

            title = _nearby_title_above(page_data.words, bbox)
            tables_out.append(
                CandidateTable(
                    bbox=bbox,
                    rows=grid_rows,
                    source="vector_ruled",
                    title=title,
                    cell_meta=grid_meta,
                )
            )

    return tables_out, all_bboxes


def _detect_pdfplumber_fallback_tables(
    plumber_page: Any,
    page_data: PageData,
    existing_boxes: list[tuple[float, float, float, float]],
) -> tuple[list[CandidateTable], list[tuple[float, float, float, float]]]:
    """Run pdfplumber for any ruled tables missed by the lattice detector."""
    tables_out: list[CandidateTable] = []
    extra_boxes: list[tuple[float, float, float, float]] = []
    found = plumber_page.find_tables(
        table_settings={
            "vertical_strategy": "lines",
            "horizontal_strategy": "lines",
            "snap_tolerance": 4,
            "join_tolerance": 4,
            "edge_min_length": 12,
        }
    )
    page_area = page_data.width * page_data.height
    for tbl in found:
        bx0, by0, bx1, by1 = [float(v) for v in tbl.bbox]
        bw, bh = bx1 - bx0, by1 - by0
        if bw < 60 or bh < 25 or bw * bh > 0.72 * page_area:
            continue
        bbox = (bx0, by0, bx1, by1)
        if any(_boxes_overlap(bbox, eb, 0.35) for eb in existing_boxes):
            continue

        grid_rows: list[list[str]] = []
        grid_meta: list[list[list[dict[str, Any]]]] = []
        for row_obj in tbl.rows:
            row_cells_txt: list[str] = []
            row_cells_meta: list[list[dict[str, Any]]] = []
            for cell_bbox in row_obj.cells:
                if cell_bbox is None:
                    row_cells_txt.append("")
                    row_cells_meta.append([])
                    continue
                cx0, cy0, cx1, cy1 = [float(v) for v in cell_bbox]
                c_words = _words_in_bbox(page_data.words, (cx0, cy0, cx1, cy1), pad=-0.4)
                txt, meta = _cell_text_and_meta_from_words(c_words)
                row_cells_txt.append(txt)
                row_cells_meta.append(meta)
            if any(c.strip() for c in row_cells_txt):
                grid_rows.append(row_cells_txt)
                grid_meta.append(row_cells_meta)

        if len(grid_rows) >= 2:
            title = _nearby_title_above(page_data.words, bbox)
            cand_tbl = CandidateTable(
                bbox=bbox,
                rows=grid_rows,
                source="vector_ruled",
                title=title,
                cell_meta=grid_meta,
            )
            if is_bom_table(cand_tbl):
                extra_boxes.append(bbox)
                tables_out.append(cand_tbl)

    return tables_out, extra_boxes


def _split_line_into_segments(
    line_words: list[TextWord],
    gap_threshold: float = 10.0,
) -> list[tuple[float, float, str, list[TextWord]]]:
    """Split a horizontal word line into contiguous column-header/cell segments."""
    if not line_words:
        return []
    segs: list[list[TextWord]] = [[line_words[0]]]
    for w in line_words[1:]:
        prev = segs[-1][-1]
        gap = w.x0 - prev.x1
        local_thresh = max(gap_threshold, 1.3 * max(w.y1 - w.y0, prev.y1 - prev.y0))
        if gap > local_thresh:
            segs.append([w])
        else:
            segs[-1].append(w)

    out: list[tuple[float, float, str, list[TextWord]]] = []
    for grp in segs:
        txt = " ".join(w.text for w in grp).strip()
        out.append((grp[0].x0, grp[-1].x1, txt, grp))
    return out


def _find_header_runs_in_line(
    segs: list[tuple[float, float, str, list[TextWord]]],
) -> list[list[tuple[float, float, str, list[TextWord]]]]:
    """Split a horizontal line of segments into one or more side-by-side table headers."""
    runs: list[list[tuple[float, float, str, list[TextWord]]]] = []
    current: list[tuple[float, float, str, list[TextWord]]] = []
    seen_roles: set[str] = set()

    for seg in segs:
        role = map_header_role(seg[2])
        if role is not None:
            if role in seen_roles and len(current) >= 2:
                runs.append(current)
                current = [seg]
                seen_roles = {role}
                continue
            seen_roles.add(role)
        current.append(seg)

    if current:
        runs.append(current)
    return runs


def _detect_borderless_tables_from_words(
    words: list[TextWord],
    page_data: PageData,
    existing_boxes: list[tuple[float, float, float, float]],
    source_tag: str,
) -> list[CandidateTable]:
    """Detect borderless / horizontal-rule-only / striped tables via header & anchor-Y clustering."""
    fx0, fy0, fx1, fy1 = _get_inner_frame(page_data)
    usable_words = [
        w
        for w in words
        if w.x0 >= fx0 - 1.0
        and w.x1 <= fx1 + 1.0
        and w.y0 >= fy0 - 1.0
        and w.y1 <= fy1 + 1.0
        and not any(
            _boxes_overlap((w.x0, w.y0, w.x1, w.y1), eb, 0.45) for eb in existing_boxes
        )
    ]
    if not usable_words:
        return []

    lines = _group_words_into_lines(usable_words, y_tol=4.0)
    detected: list[CandidateTable] = []
    used_spans: list[tuple[float, float, float, float]] = list(existing_boxes)

    for line_idx, ln in enumerate(lines):
        segs = _split_line_into_segments(ln, gap_threshold=9.0)
        if len(segs) < 2:
            continue

        header_runs = _find_header_runs_in_line(segs)
        valid_runs: list[
            tuple[list[tuple[float, float, str, list[TextWord]]], dict[int, str]]
        ] = []
        for run in header_runs:
            role_indices = [
                i for i, s in enumerate(run) if map_header_role(s[2]) is not None
            ]
            if len(role_indices) < 2:
                continue
            trimmed = run[role_indices[0] : role_indices[-1] + 1]
            core_cnt, col_roles, neg_hits = score_header_row([s[2] for s in trimmed])
            roles_set = set(col_roles.values())
            if (
                core_cnt >= 2
                and neg_hits == 0
                and ("item" in roles_set or "quantity" in roles_set)
                and bool(
                    roles_set & {"description", "description_or_part", "part_number"}
                )
            ):
                valid_runs.append((trimmed, col_roles))

        if not valid_runs:
            continue

        for run_idx, (hdr_segs, col_roles) in enumerate(valid_runs):
            hdr_y0 = min(w.y0 for s in hdr_segs for w in s[3])
            hdr_y1 = max(w.y1 for s in hdr_segs for w in s[3])

            tbl_x0 = max(fx0, hdr_segs[0][0] - 18.0)
            if run_idx > 0:
                prev_end = valid_runs[run_idx - 1][0][-1][1]
                tbl_x0 = max(tbl_x0, 0.5 * (prev_end + hdr_segs[0][0]))
            tbl_x1 = min(fx1, hdr_segs[-1][1] + 24.0)
            if run_idx + 1 < len(valid_runs):
                next_start = valid_runs[run_idx + 1][0][0][0]
                tbl_x1 = min(tbl_x1, 0.5 * (hdr_segs[-1][1] + next_start))

            if any(
                _boxes_overlap((tbl_x0, hdr_y0, tbl_x1, hdr_y1), ub, 0.4)
                for ub in used_spans
            ):
                continue

            col_bounds: list[tuple[float, float]] = []
            for ci, seg in enumerate(hdr_segs):
                left = tbl_x0 if ci == 0 else 0.5 * (hdr_segs[ci - 1][1] + seg[0])
                right = (
                    tbl_x1
                    if ci == len(hdr_segs) - 1
                    else 0.5 * (seg[1] + hdr_segs[ci + 1][0])
                )
                col_bounds.append((left, right))

            def collect_direction(step: int) -> list[list[TextWord]]:
                collected: list[list[TextWord]] = []
                prev_y = hdr_y1 if step > 0 else hdr_y0
                idx = line_idx + step
                gaps: list[float] = []
                while 0 <= idx < len(lines):
                    cand_words = [
                        w
                        for w in lines[idx]
                        if w.x1 >= tbl_x0 and w.x0 <= tbl_x1
                    ]
                    if not cand_words:
                        idx += step
                        continue
                    cy = sum(0.5 * (w.y0 + w.y1) for w in cand_words) / len(cand_words)
                    dy = abs(cy - prev_y)
                    max_gap = max(28.0, 2.8 * (sum(gaps) / len(gaps))) if gaps else 38.0
                    if dy > max_gap and len(collected) >= 1:
                        break
                    joined = " ".join(w.text for w in cand_words).lower()
                    if any(
                        kw in joined
                        for kw in (
                            "kestrel machine works",
                            "drawing no",
                            "unless otherwise",
                            "notes:",
                            "parts list",
                            "fixing kit",
                        )
                    ):
                        break
                    if any(
                        _boxes_overlap((w.x0, w.y0, w.x1, w.y1), ub, 0.45)
                        for ub in used_spans
                        for w in cand_words
                    ):
                        break
                    if len(cand_words) == 1 and dy > 24.0:
                        break
                    if gaps or dy <= 32.0:
                        gaps.append(dy)
                    collected.append(cand_words)
                    prev_y = cy
                    idx += step
                return collected

            down_lines = collect_direction(+1)
            up_lines = collect_direction(-1) if len(down_lines) < 2 else []
            is_bottom_up = len(up_lines) > len(down_lines)
            data_lines = up_lines if is_bottom_up else down_lines
            if not data_lines:
                continue

            # Flatten collected data words and assign to columns
            all_data_words = [w for dl in data_lines for w in dl]

            def word_col_idx(w: TextWord) -> int:
                wcx = 0.5 * (w.x0 + w.x1)
                for ci, (c0, c1) in enumerate(col_bounds):
                    if c0 <= wcx <= c1:
                        return ci
                return min(
                    range(len(col_bounds)),
                    key=lambda ci: abs(wcx - 0.5 * (col_bounds[ci][0] + col_bounds[ci][1])),
                )

            item_cols = [c for c, r in col_roles.items() if r == "item"]
            qty_cols = [c for c, r in col_roles.items() if r == "quantity"]
            anchor_cols = item_cols if item_cols else qty_cols

            anchor_words = [w for w in all_data_words if word_col_idx(w) in anchor_cols]
            anchor_lines = _group_words_into_lines(anchor_words, y_tol=4.5)
            anchor_ys = [
                sum(0.5 * (w.y0 + w.y1) for w in al) / len(al)
                for al in anchor_lines
            ]

            # Add qty anchors that have no nearby item anchor (if item col missed something)
            if item_cols and qty_cols:
                qty_words = [w for w in all_data_words if word_col_idx(w) in qty_cols]
                for ql in _group_words_into_lines(qty_words, y_tol=4.5):
                    qy = sum(0.5 * (w.y0 + w.y1) for w in ql) / len(ql)
                    if not any(abs(qy - ay) <= 10.0 for ay in anchor_ys):
                        anchor_ys.append(qy)
                anchor_ys.sort()

            if not anchor_ys:
                continue

            if len(anchor_ys) >= 2:
                pitches = [
                    anchor_ys[i + 1] - anchor_ys[i]
                    for i in range(len(anchor_ys) - 1)
                    if anchor_ys[i + 1] - anchor_ys[i] > 5.0
                ]
                med_pitch = sorted(pitches)[len(pitches) // 2] if pitches else 22.0
            else:
                med_pitch = 22.0
            max_y_dist = max(16.0, 0.72 * med_pitch)

            logical_rows_words: list[list[list[TextWord]]] = [
                [[] for _ in col_bounds] for _ in anchor_ys
            ]
            for w in all_data_words:
                wcy = 0.5 * (w.y0 + w.y1)
                best_ri = min(
                    range(len(anchor_ys)),
                    key=lambda ri: abs(wcy - anchor_ys[ri]),
                )
                if abs(wcy - anchor_ys[best_ri]) <= max_y_dist:
                    logical_rows_words[best_ri][word_col_idx(w)].append(w)

            hdr_texts = [s[2] for s in hdr_segs]
            hdr_meta = [
                [{"text": s[2], "size": s[3][0].font_size, "color": s[3][0].color}]
                for s in hdr_segs
            ]

            grid_rows: list[list[str]] = []
            grid_meta: list[list[list[dict[str, Any]]]] = []
            for row_buckets in logical_rows_words:
                if not any(row_buckets):
                    continue
                row_txt: list[str] = []
                row_m: list[list[dict[str, Any]]] = []
                for bwords in row_buckets:
                    txt, meta = _cell_text_and_meta_from_words(bwords)
                    row_txt.append(txt)
                    row_m.append(meta)
                grid_rows.append(row_txt)
                grid_meta.append(row_m)

            if not grid_rows:
                continue

            if is_bottom_up:
                grid_rows = grid_rows + [hdr_texts]
                grid_meta = grid_meta + [hdr_meta]
            else:
                grid_rows = [hdr_texts] + grid_rows
                grid_meta = [hdr_meta] + grid_meta

            all_w = all_data_words + [w for s in hdr_segs for w in s[3]]
            bx0 = min(w.x0 for w in all_w)
            by0 = min(w.y0 for w in all_w)
            bx1 = max(w.x1 for w in all_w)
            by1 = max(w.y1 for w in all_w)

            title = _nearby_title_above(usable_words, (bx0, by0, bx1, by1), max_dist=30.0)
            used_spans.append((bx0, by0, bx1, by1))
            detected.append(
                CandidateTable(
                    bbox=(bx0, by0, bx1, by1),
                    rows=grid_rows,
                    source=source_tag,
                    title=title,
                    cell_meta=grid_meta,
                )
            )

    return detected


def _map_words_to_grid_preview(
    words: list[TextWord],
    x_lines_pt: list[float],
    y_lines_pt: list[float],
) -> list[list[str]]:
    """Quickly map full-page OCR words into a detected pixel grid for BOM classification."""
    rows: list[list[str]] = []
    for r in range(len(y_lines_pt) - 1):
        y0, y1 = y_lines_pt[r], y_lines_pt[r + 1]
        if y1 - y0 < 3.0:
            continue
        row_cells: list[str] = []
        for c in range(len(x_lines_pt) - 1):
            x0, x1 = x_lines_pt[c], x_lines_pt[c + 1]
            if x1 - x0 < 3.0:
                continue
            cw = _words_in_bbox(words, (x0, y0, x1, y1), pad=0.5)
            txt, _ = _cell_text_and_meta_from_words(cw)
            row_cells.append(txt)
        if any(cell.strip() for cell in row_cells):
            rows.append(row_cells)
    return rows

def _column_roles_from_preview(preview_rows: list[list[str]]) -> dict[int, str]:
    """Column index -> role (item, quantity, ...) read from the header row of a OCR preview."""
    header_idx, _ = find_header_row_index(preview_rows)
    if header_idx is None:
        return {}
    _, col_roles, _ = score_header_row(preview_rows[header_idx])
    return col_roles
def detect_bom_tables(
    page_data: PageData,
    plumber_page: Any | None = None,
    ocr_dpi: int = 300,
) -> tuple[list[CandidateTable], list[TextWord]]:
    """Detect all genuine BOM tables on a PageData (vector or scanned)."""
    candidates: list[CandidateTable] = []

    if not page_data.is_scanned:
        lattice_tables, lattice_boxes = _detect_vector_lattice_tables(page_data)
        candidates.extend(lattice_tables)

        all_ruled_boxes = list(lattice_boxes)
        if plumber_page is not None:
            fb_tables, fb_boxes = _detect_pdfplumber_fallback_tables(
                plumber_page, page_data, lattice_boxes
            )
            candidates.extend(fb_tables)
            all_ruled_boxes.extend(fb_boxes)

        candidates.extend(
            _detect_borderless_tables_from_words(
                page_data.words,
                page_data,
                all_ruled_boxes,
                source_tag="vector_borderless",
            )
        )
        bom_tables = [t for t in candidates if is_bom_table(t)]
        return bom_tables, page_data.words

    # Scanned page path
    bgr = page_data.get_image(dpi=ocr_dpi)
    gray = preprocess_image(bgr)
    scale = 72.0 / ocr_dpi

    ocr_words = ocr_page_words(gray, dpi=ocr_dpi)
    grids = detect_ruled_grids_in_image(gray, dpi=ocr_dpi)

    ruled_boxes: list[tuple[float, float, float, float]] = []
    for grid in grids:
        bx0, by0, bx1, by1 = grid["bbox_pt"]
        ruled_boxes.append((bx0, by0, bx1, by1))

        preview_rows = ocr_table_header_preview(gray, grid)
        title = _nearby_title_above(ocr_words, (bx0, by0, bx1, by1))
        preview_tbl = CandidateTable(
            bbox=(bx0, by0, bx1, by1),
            rows=preview_rows,
            source="ocr_ruled",
            title=title,
            grid_info=grid,
        )
        if is_bom_table(preview_tbl):
            hq_rows = extract_grid_cells_ocr(
                gray, grid, col_roles=_column_roles_from_preview(preview_rows)
            )
            hq_tbl = CandidateTable(
                bbox=(bx0, by0, bx1, by1),
                rows=hq_rows,
                source="ocr_ruled",
                title=title,
                grid_info=grid,
            )
            candidates.append(hq_tbl if is_bom_table(hq_tbl) else preview_tbl)

    borderless = _detect_borderless_tables_from_words(
        ocr_words,
        page_data,
        ruled_boxes,
        source_tag="ocr_borderless",
    )
    for bt in borderless:
        if is_bom_table(bt):
            candidates.append(bt)

    return candidates, ocr_words
