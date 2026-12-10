"""Page layout reconstruction and OCR for scanned PDF pages.

Three of the five policy wordings in the dataset (home, motor, personal accident) are
scanned images without a text layer, so OCR is a required pipeline stage, not an edge case.

Engine (``OCR_ENGINE``)
-----------------------
* ``rapidocr`` (default) — PaddleOCR detection + recognition models run through ONNX Runtime.
  Pure pip install, so the *same* engine and models run on a laptop, in the Docker image and
  in CI, which keeps offline experiments and production consistent. ONNX Runtime is already
  a dependency of the embedding stack.
* ``none`` — disable OCR (image-only pages are reported as empty and counted).

Layout reconstruction (shared by OCR and born-digital pages)
------------------------------------------------------------
Both pdfium's text layer and the OCR engine give us positioned text runs:
``(x0, y0, x1, y1, text)`` with y growing downwards. ``lines_to_text`` sorts them into
reading order, merges runs that sit on the same baseline (joining without a space when the
horizontal gap is tiny, e.g. ``Benefits`` + ``:``), and starts a new paragraph when the
vertical gap exceeds ~0.9x the median line height or a line begins with a list marker
(``(1)``, ``a)``, ``1.``, ``-``). Using one algorithm for both kinds of page means the parser
downstream sees the same structure regardless of how the text was obtained.

Caching
-------
OCR costs seconds per page. Results are cached on disk by (file SHA-256, page, engine, dpi),
so re-indexing for experiments or after a crash does not redo it. In Docker the cache is a
volume shared by all workers.
"""

from __future__ import annotations

import hashlib
import os
import re
import statistics
import threading
from pathlib import Path

from ragcommon.logging import get_logger

log = get_logger("ingestion.ocr")

OCR_ENGINE = os.environ.get("OCR_ENGINE", "rapidocr").lower()
OCR_DPI = int(os.environ.get("OCR_DPI", "300"))
OCR_MIN_CONFIDENCE = float(os.environ.get("OCR_MIN_CONFIDENCE", "0.5"))

_LIST_MARKER = re.compile(r"^(\(?[0-9]{1,2}[).]|\(?[ivxIVX]{1,4}[).]|\(?[a-hA-H][).]|[-*•])\s")
_engine = None
_engine_lock = threading.Lock()

Run = tuple[float, float, float, float, str]


def _find_gutter(runs: list[Run], h: float) -> float | None:
    """x position of a column gutter, or None for a single-column page.

    A gutter is a vertical band (>= 2 line-heights wide, in the middle half of the text area)
    that almost no run crosses. To avoid splitting tables (label ... value), both sides must
    carry real prose: >= 20% of the characters and >= 15 characters per row on average.
    """
    x_min = min(r[0] for r in runs)
    x_max = max(r[2] for r in runs)
    width = x_max - x_min
    if width < 20 * h or len(runs) < 10:
        return None
    step = h / 2
    n_bins = int(width / step) + 1
    cover = [0] * n_bins
    for x0, _, x1, _, _ in runs:
        for b in range(int((x0 - x_min) / step), min(n_bins, int((x1 - x_min) / step) + 1)):
            cover[b] += 1
    tol = max(1, int(0.03 * len(runs)))
    best, start = None, None
    for b in range(n_bins + 1):
        empty = b < n_bins and cover[b] <= tol
        if empty and start is None:
            start = b
        elif not empty and start is not None:
            lo, hi = x_min + start * step, x_min + b * step
            centre = (lo + hi) / 2
            if hi - lo >= 2 * h and x_min + 0.25 * width <= centre <= x_min + 0.75 * width:
                if best is None or hi - lo > best[1] - best[0]:
                    best = (lo, hi)
            start = None
    if best is None:
        return None
    split = (best[0] + best[1]) / 2
    total = sum(len(r[4]) for r in runs)
    for side in ([r for r in runs if (r[0] + r[2]) / 2 < split], [r for r in runs if (r[0] + r[2]) / 2 >= split]):
        chars = sum(len(r[4]) for r in side)
        rows = len({round((r[1] + r[3]) / (2 * h)) for r in side}) or 1
        if chars < 0.2 * total or chars / rows < 15:
            return None
    return split


def lines_to_text(runs: list[Run], _depth: int = 0) -> str:
    """Rebuild reading order and paragraphs from positioned text runs."""
    runs = [r for r in runs if r[4].strip()]
    if not runs:
        return ""
    heights = [y1 - y0 for _, y0, _, y1, _ in runs if y1 > y0]
    h = statistics.median(heights) if heights else 10.0
    # 0. multi-column pages: read each column top-to-bottom, left column first
    if _depth < 2:
        split = _find_gutter(runs, h)
        if split is not None:
            left = [r for r in runs if (r[0] + r[2]) / 2 < split]
            right = [r for r in runs if (r[0] + r[2]) / 2 >= split]
            return "\n\n".join(t for t in (lines_to_text(left, _depth + 1), lines_to_text(right, _depth + 1)) if t)
    # 1. group runs that sit on the same text line
    runs = sorted(runs, key=lambda r: ((r[1] + r[3]) / 2, r[0]))
    rows: list[list] = []
    for run in runs:
        yc = (run[1] + run[3]) / 2
        if rows and abs(yc - rows[-1][0]) < 0.5 * h:
            rows[-1][1].append(run)
        else:
            rows.append([yc, [run]])
    # 2. build each line, then paragraphs from vertical gaps and list markers
    paragraphs: list[list[str]] = []
    prev_bottom = None
    for _, row in rows:
        row.sort(key=lambda r: r[0])
        text, prev_raw = "", ""
        prev_x1 = None
        for x0, _, x1, _, raw in row:
            t = " ".join(raw.split())
            if text:
                gap = x0 - prev_x1 if prev_x1 is not None else h
                # pdfium splits runs mid-word at kerning changes ("as d" + "etermined", gap ~0.15h);
                # a real word space is either inside the run text or a visibly wider gap.
                touching = gap < 0.3 * h and not raw[:1].isspace() and not prev_raw[-1:].isspace()
                if not touching:
                    text += " "
            text += t
            prev_x1, prev_raw = x1, raw
        top = min(r[1] for r in row)
        bottom = max(r[3] for r in row)
        new_para = prev_bottom is None or (top - prev_bottom) > 0.9 * h or bool(_LIST_MARKER.match(text))
        if new_para:
            paragraphs.append([text])
        else:
            paragraphs[-1].append(text)
        prev_bottom = bottom
    return "\n\n".join("\n".join(p) for p in paragraphs)


def _rapid_engine():
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                try:
                    from rapidocr import RapidOCR  # rapidocr >= 2

                    _engine = ("v2", RapidOCR())
                except ImportError:
                    from rapidocr_onnxruntime import RapidOCR  # legacy package name

                    _engine = ("v1", RapidOCR())
    return _engine


def _rapid_runs(img) -> list[Run]:
    kind, engine = _rapid_engine()
    if kind == "v2":
        res = engine(img)
        if res is None or res.boxes is None:
            return []
        items = zip(res.boxes, res.txts, res.scores)
    else:
        res, _ = engine(img)
        items = ((b, t, s) for b, t, s in (res or []))
    runs = []
    for box, text, score in items:
        if float(score) < OCR_MIN_CONFIDENCE or not str(text).strip():
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        runs.append((min(xs), min(ys), max(xs), max(ys), str(text).strip()))
    return runs


def _cache_path(file_hash: str, page_no: int) -> Path | None:
    cache_dir = os.environ.get("OCR_CACHE_DIR", "")
    if not cache_dir or not file_hash:
        return None
    return Path(cache_dir) / f"{file_hash[:32]}_p{page_no}_{OCR_ENGINE}_{OCR_DPI}.txt"


def ocr_pdfium_page(page, file_hash: str = "", page_no: int = 0) -> str:
    """OCR one pypdfium2 page. Returns '' if OCR is disabled or fails (the caller counts it)."""
    if OCR_ENGINE == "none":
        return ""
    cache = _cache_path(file_hash, page_no)
    if cache and cache.is_file():
        return cache.read_text(encoding="utf-8")
    try:
        bitmap = page.render(scale=OCR_DPI / 72, rev_byteorder=True)  # RGB(A) order
        img = bitmap.to_numpy()
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        text = lines_to_text(_rapid_runs(img))
    except Exception as exc:
        log.warning("ocr_failed", extra={"page": page_no, "engine": OCR_ENGINE, "error": str(exc)})
        return ""
    if cache and text:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(text, encoding="utf-8")
    return text


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
