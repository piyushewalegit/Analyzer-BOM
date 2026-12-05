"""PDF reading, page classification (text vs scanned), and geometry extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pymupdf as fitz


@dataclass
class TextWord:
    """Single word with bounding box and typography metadata in PDF point coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    block_no: int = 0
    line_no: int = 0
    word_no: int = 0
    font_size: float = 0.0
    color: int = 0


@dataclass
class PageData:
    """Structured representation of a single PDF page."""

    page_num: int  # 1-based page index
    width: float
    height: float
    is_scanned: bool
    words: list[TextWord] = field(default_factory=list)
    h_lines: list[tuple[float, float, float, float]] = field(default_factory=list)
    v_lines: list[tuple[float, float, float, float]] = field(default_factory=list)
    rects: list[tuple[float, float, float, float, bool]] = field(default_factory=list)
    circles: list[tuple[float, float, float]] = field(default_factory=list)
    raw_text: str = ""
    inner_frame: tuple[float, float, float, float] | None = None
    _fitz_page: Any = None
    _rendered_bgr: np.ndarray | None = None
    _render_dpi: int = 0

    def get_image(self, dpi: int = 300) -> np.ndarray:
        """Render the PDF page as a BGR numpy array at the requested DPI (cached)."""
        if self._rendered_bgr is not None and self._render_dpi == dpi:
            return self._rendered_bgr
        if self._fitz_page is None:
            raise RuntimeError(f"Page {self.page_num} has no underlying fitz.Page")
        zoom = dpi / 72.0
        pix = self._fitz_page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        if pix.n == 3:
            # PyMuPDF outputs RGB; convert to BGR for OpenCV
            img = img[:, :, ::-1].copy()
        elif pix.n == 1:
            img = np.repeat(img, 3, axis=2)
        self._rendered_bgr = img
        self._render_dpi = dpi
        return img


def _extract_words_with_spans(page: fitz.Page) -> list[TextWord]:
    """Extract words with font size and color metadata from PyMuPDF text dict."""
    raw_words = page.get_text("words") or []
    # Build span lookup for font size & color using center coordinates
    span_entries: list[tuple[float, float, float, float, float, int]] = []
    text_dict = page.get_text("dict") or {}
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                bbox = span.get("bbox")
                if not bbox:
                    continue
                span_entries.append(
                    (
                        bbox[0],
                        bbox[1],
                        bbox[2],
                        bbox[3],
                        float(span.get("size", 0.0)),
                        int(span.get("color", 0)),
                    )
                )

    words: list[TextWord] = []
    for item in raw_words:
        x0, y0, x1, y1, text, block_no, line_no, word_no = item
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        font_size = 0.0
        color = 0
        for sx0, sy0, sx1, sy1, fsize, scolor in span_entries:
            if sx0 - 1.5 <= cx <= sx1 + 1.5 and sy0 - 1.5 <= cy <= sy1 + 1.5:
                font_size = fsize
                color = scolor
                break
        words.append(
            TextWord(
                x0=float(x0),
                y0=float(y0),
                x1=float(x1),
                y1=float(y1),
                text=str(text),
                block_no=int(block_no),
                line_no=int(line_no),
                word_no=int(word_no),
                font_size=font_size,
                color=color,
            )
        )
    return words


def _extract_vector_geometry(
    page: fitz.Page,
) -> tuple[
    list[tuple[float, float, float, float]],
    list[tuple[float, float, float, float]],
    list[tuple[float, float, float, float, bool]],
    list[tuple[float, float, float]],
]:
    """Extract horizontal lines, vertical lines, rectangles, and circles from drawings."""
    h_lines: list[tuple[float, float, float, float]] = []
    v_lines: list[tuple[float, float, float, float]] = []
    rects: list[tuple[float, float, float, float, bool]] = []
    circles: list[tuple[float, float, float]] = []

    drawings = page.get_drawings() or []
    for d in drawings:
        items = d.get("items", [])
        fill = d.get("fill")
        stroke = d.get("color")
        is_filled = fill is not None and stroke is None

        # Detect circles (closed curve path with nearly square bounding box)
        rect = d.get("rect")
        if rect is not None:
            rw = float(rect.x1 - rect.x0)
            rh = float(rect.y1 - rect.y0)
            if (
                8.0 <= rw <= 48.0
                and 8.0 <= rh <= 48.0
                and abs(rw - rh) <= max(2.5, 0.18 * max(rw, rh))
                and any(it[0] == "c" for it in items)
            ):
                cx = 0.5 * (float(rect.x0) + float(rect.x1))
                cy = 0.5 * (float(rect.y0) + float(rect.y1))
                r = 0.25 * (rw + rh)
                circles.append((cx, cy, r))

        for it in items:
            kind = it[0]
            if kind == "l":
                p1, p2 = it[1], it[2]
                x0, y0 = float(p1.x), float(p1.y)
                x1, y1 = float(p2.x), float(p2.y)
                if abs(y0 - y1) <= 1.0 and abs(x1 - x0) >= 4.0:
                    lx0, lx1 = min(x0, x1), max(x0, x1)
                    ym = 0.5 * (y0 + y1)
                    h_lines.append((lx0, ym, lx1, ym))
                elif abs(x0 - x1) <= 1.0 and abs(y1 - y0) >= 4.0:
                    ly0, ly1 = min(y0, y1), max(y0, y1)
                    xm = 0.5 * (x0 + x1)
                    v_lines.append((xm, ly0, xm, ly1))
            elif kind == "re":
                r = it[1]
                rx0, ry0, rx1, ry1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
                if rx1 > rx0 and ry1 > ry0:
                    rects.append((rx0, ry0, rx1, ry1, is_filled))
                    if stroke is not None:
                        h_lines.append((rx0, ry0, rx1, ry0))
                        h_lines.append((rx0, ry1, rx1, ry1))
                        v_lines.append((rx0, ry0, rx0, ry1))
                        v_lines.append((rx1, ry0, rx1, ry1))

    return h_lines, v_lines, rects, circles


def _is_page_scanned(page: fitz.Page, words: list[TextWord]) -> bool:
    """Classify a PDF page as scanned if it lacks a usable vector text layer."""
    alnum_chars = sum(sum(c.isalnum() for c in w.text) for w in words)
    if alnum_chars >= 40 and len(words) >= 12:
        return False

    images = page.get_images(full=True) or []
    if images and alnum_chars < 40:
        return True

    # Empty or very sparse image-only page
    return len(words) < 5 and len(images) > 0


def _compute_inner_frame(
    width: float,
    height: float,
    h_lines: list[tuple[float, float, float, float]],
    v_lines: list[tuple[float, float, float, float]],
    rects: list[tuple[float, float, float, float, bool]],
) -> tuple[float, float, float, float] | None:
    """Find the inner sheet drawing frame rectangle (excluding outer grid zone)."""
    best_rect: tuple[float, float, float, float] | None = None
    best_area = 0.0
    for x0, y0, x1, y1, is_filled in rects:
        if is_filled:
            continue
        rw, rh = x1 - x0, y1 - y0
        if rw >= 0.72 * width and rh >= 0.72 * height and rw <= 0.985 * width:
            area = rw * rh
            if area > best_area:
                best_area = area
                best_rect = (x0, y0, x1, y1)
    if best_rect is not None:
        return best_rect

    # Fallback: derive frame from long outer H/V lines spanning >= 75% of page
    long_h = [ln for ln in h_lines if (ln[2] - ln[0]) >= 0.75 * width]
    long_v = [ln for ln in v_lines if (ln[3] - ln[1]) >= 0.75 * height]
    if len(long_h) >= 2 and len(long_v) >= 2:
        fx0 = min(ln[0] for ln in long_v)
        fx1 = max(ln[0] for ln in long_v)
        fy0 = min(ln[1] for ln in long_h)
        fy1 = max(ln[1] for ln in long_h)
        if (fx1 - fx0) >= 0.72 * width and (fy1 - fy0) >= 0.72 * height:
            return (fx0, fy0, fx1, fy1)
    return None


def load_pdf_pages(doc: fitz.Document) -> list[PageData]:
    """Read all pages from an open PyMuPDF document into PageData objects."""
    pages: list[PageData] = []
    for idx in range(len(doc)):
        page = doc[idx]
        rect = page.rect
        words = _extract_words_with_spans(page)
        scanned = _is_page_scanned(page, words)
        if scanned:
            h_lines, v_lines, rects, circles = [], [], [], []
            raw_text = ""
            inner_frame = None
        else:
            h_lines, v_lines, rects, circles = _extract_vector_geometry(page)
            raw_text = page.get_text("text") or ""
            inner_frame = _compute_inner_frame(
                float(rect.width), float(rect.height), h_lines, v_lines, rects
            )

        pages.append(
            PageData(
                page_num=idx + 1,
                width=float(rect.width),
                height=float(rect.height),
                is_scanned=scanned,
                words=words,
                h_lines=h_lines,
                v_lines=v_lines,
                rects=rects,
                circles=circles,
                raw_text=raw_text,
                inner_frame=inner_frame,
                _fitz_page=page,
            )
        )
    return pages
