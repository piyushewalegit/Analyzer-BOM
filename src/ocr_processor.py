"""Image preprocessing, morphological table grid detection, and Tesseract OCR."""

from __future__ import annotations

import os
import re
import shutil
from typing import Any

import cv2
import numpy as np
import pytesseract

from src.pdf_reader import TextWord


def configure_tesseract() -> str | None:
    """Locate the Tesseract executable and configure pytesseract."""
    candidates = [
        os.environ.get("TESSERACT_CMD", ""),
        shutil.which("tesseract") or "",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\ProgramData\chocolatey\bin\tesseract.exe",
        os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return path
    return None


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate small skew angle (degrees) using long horizontal/vertical lines."""
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = gray.shape
    min_len = max(80, min(w, h) // 12)
    lines = cv2.HoughLinesP(
        inv,
        rho=1,
        theta=np.pi / 360.0,
        threshold=120,
        minLineLength=min_len,
        maxLineGap=15,
    )
    if lines is None:
        return 0.0

    angles: list[float] = []
    for seg in lines.reshape(-1, 4):
        x1, y1, x2, y2 = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            continue
        length = float(np.hypot(dx, dy))
        if length < min_len:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        # Normalize horizontal lines into [-45, 45] and vertical lines into [-45, 45]
        if -10.0 <= ang <= 10.0:
            angles.append(ang)
        elif 80.0 <= ang <= 100.0:
            angles.append(ang - 90.0)
        elif -100.0 <= ang <= -80.0:
            angles.append(ang + 90.0)

    if len(angles) < 3:
        return 0.0
    med = float(np.median(angles))
    if 0.05 < abs(med) <= 6.0:
        return med
    return 0.0


def _rotate_gray(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate grayscale image by angle_deg with white background fill."""
    if abs(angle_deg) < 0.05:
        return gray
    h, w = gray.shape
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        gray,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def _remove_speckles(gray: np.ndarray) -> np.ndarray:
    """Remove tiny isolated salt-and-pepper scan speckles while preserving text."""
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    if num_labels <= 1:
        return gray

    areas = stats[:, cv2.CC_STAT_AREA]
    widths = stats[:, cv2.CC_STAT_WIDTH]
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    # Remove only isolated tiny dots (<= 4 px area and <= 2x2 bounding box)
    speckle_ids = np.where((areas <= 4) & (widths <= 2) & (heights <= 2))[0]
    speckle_ids = speckle_ids[speckle_ids > 0]  # skip background 0
    if len(speckle_ids) == 0:
        return gray

    cleaned = gray.copy()
    mask = np.isin(labels, speckle_ids)
    cleaned[mask] = 255
    return cleaned


def preprocess_image(bgr_img: np.ndarray) -> np.ndarray:
    """Convert to grayscale, deskew, and remove isolated scan speckles."""
    if bgr_img.ndim == 3:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr_img.copy()

    angle = _estimate_skew_angle(gray)
    if abs(angle) >= 0.05:
        gray = _rotate_gray(gray, angle)

    gray = _remove_speckles(gray)
    return gray


def _cluster_positions(indices: np.ndarray, max_gap: int = 4) -> list[int]:
    """Group adjacent line pixel indices and return the midpoint of each line."""
    if len(indices) == 0:
        return []
    groups: list[list[int]] = [[int(indices[0])]]
    for idx in indices[1:]:
        idx_i = int(idx)
        if idx_i - groups[-1][-1] <= max_gap:
            groups[-1].append(idx_i)
        else:
            groups.append([idx_i])
    return [int(round(sum(g) / len(g))) for g in groups]


def detect_ruled_grids_in_image(
    gray: np.ndarray,
    dpi: int = 300,
) -> list[dict[str, Any]]:
    """Detect rectangular ruled table grids by clustering enclosed rectangular table cells.

    Using interior rectangular cells prevents tables touching the sheet frame
    from merging with the outer drawing border, revision tables, or geometry.
    """
    h, w = gray.shape
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h_kernel_len = max(35, w // 55)
    v_kernel_len = max(25, h // 65)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_kernel_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_kernel_len))

    h_mask = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel)
    v_mask = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel)

    h_mask_d = cv2.dilate(h_mask, np.ones((3, 3), np.uint8), iterations=1)
    v_mask_d = cv2.dilate(v_mask, np.ones((3, 3), np.uint8), iterations=1)
    grid_mask = cv2.bitwise_or(h_mask_d, v_mask_d)

    # Invert grid_mask so enclosed table cells become white connected components
    cells_mask = cv2.bitwise_not(grid_mask)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cells_mask, connectivity=4)

    cell_rects: list[tuple[int, int, int, int]] = []
    for lbl in range(1, num_labels):
        cx, cy, cw, ch, area = [int(v) for v in stats[lbl]]
        if cw < 24 or ch < 20:
            continue
        if cw > int(0.65 * w) or ch > int(0.28 * h):
            continue
        extent = area / float(cw * ch)
        if extent < 0.78:
            continue
        cell_rects.append((cx, cy, cx + cw, cy + ch))

    if not cell_rects:
        return []

    # Cluster adjacent cells into individual tables (cells separated by <= 14 px)
    n_cells = len(cell_rects)
    visited = [False] * n_cells
    clusters: list[list[tuple[int, int, int, int]]] = []

    for i in range(n_cells):
        if visited[i]:
            continue
        visited[i] = True
        queue = [i]
        comp: list[tuple[int, int, int, int]] = []
        while queue:
            cur = queue.pop()
            r1 = cell_rects[cur]
            comp.append(r1)
            for j in range(n_cells):
                if visited[j]:
                    continue
                r2 = cell_rects[j]
                if (
                    r1[0] - 14 <= r2[2]
                    and r2[0] - 14 <= r1[2]
                    and r1[1] - 14 <= r2[3]
                    and r2[1] - 14 <= r1[3]
                ):
                    visited[j] = True
                    queue.append(j)
        if len(comp) >= 4:
            clusters.append(comp)

    grids: list[dict[str, Any]] = []
    scale = 72.0 / dpi

    def split_comp_by_columns(comp: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
        """Split a cell cluster vertically when column structure changes (e.g. BOM above title block)."""
        y_mids = sorted(0.5 * (c[1] + c[3]) for c in comp)
        # Group cells into horizontal rows
        rows_cells: list[list[tuple[int, int, int, int]]] = []
        for cell in sorted(comp, key=lambda c: (0.5 * (c[1] + c[3]), c[0])):
            cy = 0.5 * (cell[1] + cell[3])
            if not rows_cells:
                rows_cells.append([cell])
                continue
            prev_cy = sum(0.5 * (c[1] + c[3]) for c in rows_cells[-1]) / len(rows_cells[-1])
            if abs(cy - prev_cy) <= 14:
                rows_cells[-1].append(cell)
            else:
                rows_cells.append([cell])

        def row_x_sig(rcells: list[tuple[int, int, int, int]]) -> list[int]:
            xs = [c[0] for c in rcells] + [c[2] for c in rcells]
            return _cluster_positions(np.array(sorted(xs)), max_gap=10)

        def sigs_compatible(sa: list[int], sb: list[int]) -> bool:
            if len(sa) < 3 or len(sb) < 3:
                return False
            if abs(sa[0] - sb[0]) > 35 or abs(sa[-1] - sb[-1]) > 35:
                return False
            matches = sum(1 for a in sa if any(abs(a - b) <= 12 for b in sb))
            return matches >= 3 and matches >= 0.55 * min(len(sa), len(sb))

        groups: list[list[tuple[int, int, int, int]]] = [list(rows_cells[0])]
        prev_sig = row_x_sig(rows_cells[0])
        for rc in rows_cells[1:]:
            curr_sig = row_x_sig(rc)
            if sigs_compatible(prev_sig, curr_sig):
                groups[-1].extend(rc)
                if len(curr_sig) > len(prev_sig):
                    prev_sig = curr_sig
            else:
                groups.append(list(rc))
                prev_sig = curr_sig
        return groups

    for raw_comp in clusters:
        for comp in split_comp_by_columns(raw_comp):
            if len(comp) < 4:
                continue
            x_edges = [c[0] for c in comp] + [c[2] for c in comp]
            y_edges = [c[1] for c in comp] + [c[3] for c in comp]
            x_lines = _cluster_positions(np.array(sorted(x_edges)), max_gap=10)
            y_lines = _cluster_positions(np.array(sorted(y_edges)), max_gap=10)

            if len(x_lines) < 3 or len(y_lines) < 3:
                continue

            gx0, gy0, gx1, gy1 = x_lines[0], y_lines[0], x_lines[-1], y_lines[-1]
            if gx1 - gx0 < 150 or gy1 - gy0 < 60:
                continue

            grids.append(
                {
                    "bbox_px": (gx0, gy0, gx1, gy1),
                    "bbox_pt": (gx0 * scale, gy0 * scale, gx1 * scale, gy1 * scale),
                    "x_lines_px": x_lines,
                    "y_lines_px": y_lines,
                }
            )

    return grids


def ocr_table_header_preview(
    gray: np.ndarray,
    grid: dict[str, Any],
) -> list[list[str]]:
    """OCR only candidate header rows (top 2 and bottom 2) + scan for bottom-up headers."""
    configure_tesseract()
    x_lines: list[int] = grid["x_lines_px"]
    y_lines: list[int] = grid["y_lines_px"]
    row_ranges = [
        (y_lines[r], y_lines[r + 1])
        for r in range(len(y_lines) - 1)
        if y_lines[r + 1] - y_lines[r] >= 10
    ]
    col_ranges = [
        (x_lines[c], x_lines[c + 1])
        for c in range(len(x_lines) - 1)
        if x_lines[c + 1] - x_lines[c] >= 10
    ]
    n_rows = len(row_ranges)
    if n_rows < 2 or len(col_ranges) < 2:
        return []

    # Sample top 2 rows, bottom 2 rows, and any rows near top of title-block zone (~70-90% of tall grid)
    sample_idx = {0, min(1, n_rows - 1), n_rows - 1, max(0, n_rows - 2)}
    if n_rows >= 10:
        for r in range(max(0, n_rows - 10), n_rows):
            sample_idx.add(r)

    rows: list[list[str]] = []
    for r, (y0, y1) in enumerate(row_ranges):
        if r in sample_idx:
            rows.append([ocr_cell_crop(gray, x0, y0, x1, y1) for x0, x1 in col_ranges])
        else:
            rows.append(["1"] + ["PART"] * (len(col_ranges) - 1))
    return rows


def ocr_page_words(gray: np.ndarray, dpi: int = 300) -> list[TextWord]:
    """Run Tesseract image_to_data on a line-cleaned page and return TextWords in pt."""
    configure_tesseract()
    h, w = gray.shape
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h_mask = cv2.morphologyEx(
        inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 45), 1))
    )
    v_mask = cv2.morphologyEx(
        inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 45)))
    )
    no_lines = gray.copy()
    line_mask = cv2.bitwise_or(h_mask, v_mask)
    no_lines[line_mask > 0] = 255

    scale = 72.0 / dpi
    data = pytesseract.image_to_data(
        no_lines,
        config="--oem 3 --psm 3",
        output_type=pytesseract.Output.DICT,
    )
    words: list[TextWord] = []
    n = len(data.get("text", []))
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt:
            continue
        conf = float(data["conf"][i]) if data["conf"][i] != "-1" else -1.0
        if conf < 15 and len(txt) <= 1 and not txt.isalnum():
            continue
        x = float(data["left"][i])
        y = float(data["top"][i])
        w = float(data["width"][i])
        h = float(data["height"][i])
        if w <= 0 or h <= 0:
            continue
        words.append(
            TextWord(
                x0=x * scale,
                y0=y * scale,
                x1=(x + w) * scale,
                y1=(y + h) * scale,
                text=txt,
                block_no=int(data["block_num"][i]),
                line_no=int(data["line_num"][i]),
                word_no=int(data["word_num"][i]),
                font_size=h * scale,
                color=0,
            )
        )
    return words


def _clean_ocr_cell_text(text: str) -> str:
    """Clean minor OCR boundary artifacts from single-cell OCR output."""
    lines = []
    for ln in text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        s = re.sub(r"\s+", " ", ln).strip()
        # Strip stray pipe artifacts if a border edge bled in
        s = s.strip("|").strip()
        if s:
            lines.append(s)
    return "\n".join(lines)


def ocr_cell_crop(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> str:
    """OCR a single cropped cell interior with line margin trim, padding, and upscaling."""
    pad_trim = 4
    cx0 = max(0, x0 + pad_trim)
    cy0 = max(0, y0 + pad_trim)
    cx1 = min(gray.shape[1], x1 - pad_trim)
    cy1 = min(gray.shape[0], y1 - pad_trim)
    if cx1 - cx0 < 6 or cy1 - cy0 < 6:
        return ""

    crop = gray[cy0:cy1, cx0:cx1]
    # Fast blank check: skip empty cells without invoking Tesseract
    dark_pixels = int(np.sum(crop < 185))
    if dark_pixels < 4:
        return ""

    # Upscale small cells so thin characters and digits (e.g. '1', ',') stay crisp
    ch, cw = crop.shape
    if ch < 58:
        factor = 2 if ch >= 25 else 3
        crop = cv2.resize(crop, (cw * factor, ch * factor), interpolation=cv2.INTER_CUBIC)

    # Add crisp white padding around the text; pass clean grayscale so Tesseract's
    # adaptive LSTM binarizer preserves thin strokes better than global Otsu.
    padded = cv2.copyMakeBorder(
        crop, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255
    )

    raw_h = cy1 - cy0
    psm = 7 if raw_h <= 42 else 6
    text = pytesseract.image_to_string(
        padded, config=f"--oem 3 --psm {psm}"
    )
    cleaned = _clean_ocr_cell_text(text)

    if not cleaned and psm == 7 and dark_pixels >= 10:
        text = pytesseract.image_to_string(padded, config="--oem 3 --psm 6")
        cleaned = _clean_ocr_cell_text(text)

    return cleaned

ITEM_OK_RE = re.compile(r"^(?:\d{1,4}|[A-Za-z]\d{1,3})$")
QTY_OK_RE = re.compile(r"^(?:\d+(?:[.,]\d+)?|AR|REF)$", re.IGNORECASE)


def _erase_ruling_lines(crop: np.ndarray) -> np.ndarray:
    """Whiten long horizontal/vertical strokes (table borders) inside a cell crop."""
    _, inv = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = inv.shape
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, int(w * 0.9)), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(h * 0.9))))
    lines = cv2.bitwise_or(
        cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel),
        cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel),
    )
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    cleaned = crop.copy()
    cleaned[lines > 0] = 255
    return cleaned


def ocr_cell_whitelisted(
    gray: np.ndarray, x0: int, y0: int, x1: int, y1: int, whitelist: str
) -> str:
    """OCR one short cell (item or quantity) with a wider margin, line removal and a whitelist."""
    pad = 6
    cx0, cy0 = max(0, x0 + pad), max(0, y0 + pad)
    cx1, cy1 = min(gray.shape[1], x1 - pad), min(gray.shape[0], y1 - pad)
    if cx1 - cx0 < 6 or cy1 - cy0 < 6:
        return ""
    crop = _erase_ruling_lines(gray[cy0:cy1, cx0:cx1])
    if int(np.sum(crop < 185)) < 4:
        return ""
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    crop = cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    config = f"--oem 3 --psm 7 -c tessedit_char_whitelist={whitelist}"
    return _clean_ocr_cell_text(pytesseract.image_to_string(crop, config=config)).strip()


def _repair_short_cell(
    gray: np.ndarray, x0: int, y0: int, x1: int, y1: int, current: str, role: str
) -> str:
    """Retry an item/quantity cell whose text is not a plausible value; keep the original if the retry is no better."""
    valid = ITEM_OK_RE if role == "item" else QTY_OK_RE
    if valid.match(current.strip()):
        return current
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if role == "item" else ""
    digits_etc = "0123456789" + ("" if role == "item" else ".,")
    retry = ocr_cell_whitelisted(gray, x0, y0, x1, y1, digits_etc + letters)
    return retry if valid.match(retry) else current
def extract_grid_cells_ocr(
    gray: np.ndarray,
    grid: dict[str, Any],
    col_roles: dict[int, str] | None = None,
) -> list[list[str]]:
    """OCR every cell of a ruled grid; item and quantity columns get a stricter second pass."""
    configure_tesseract()
    x_lines: list[int] = grid["x_lines_px"]
    y_lines: list[int] = grid["y_lines_px"]
    rows: list[list[str]] = []

    for r in range(len(y_lines) - 1):
        y0, y1 = y_lines[r], y_lines[r + 1]
        if y1 - y0 < 10:
            continue
        row_cells: list[str] = []
        for c in range(len(x_lines) - 1):
            x0, x1 = x_lines[c], x_lines[c + 1]
            if x1 - x0 < 10:
                continue
            cell_txt = ocr_cell_crop(gray, x0, y0, x1, y1)
            role = (col_roles or {}).get(len(row_cells))
            if role in ("item", "quantity"):
                cell_txt = _repair_short_cell(gray, x0, y0, x1, y1, cell_txt, role)
            row_cells.append(cell_txt)
        if any(cell.strip() for cell in row_cells):
            rows.append(row_cells)

    return rows
