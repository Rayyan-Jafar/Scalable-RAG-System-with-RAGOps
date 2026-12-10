"""PDF loading, cleaning and section detection.

Pipeline per document:

1. **Extract** text per page with pypdfium2 (Google's PDFium engine, permissive licence,
   ~3 MB wheel). Positioned text runs are rebuilt into lines/paragraphs by
   ``ocr.lines_to_text``. Pages with no text layer (scanned images — 3 of the 5 policy
   wordings) are rendered and OCR'd (see ``ocr.py``); counted as ``ocr_pages`` in the logs.
2. **Clean**: normalise unicode (ligatures, smart quotes), re-join words hyphenated across
   line breaks, collapse whitespace, drop page numbers, and drop running headers/footers
   (lines that repeat on at least 40% of pages).
   Known watermark lines are removed and non-Latin paragraphs dropped.
3. **Segment** into blocks (paragraphs) and detect **section headings** (e.g.
   "SECTION II - LIABILITY TO THIRD PARTIES", "GENERAL EXCLUSIONS", "CONDITIONS"). The
   current heading is attached to every block that follows it, which is what lets an answer
   cite "Motor policy, p. 4, Section II".

Errors are raised as ``DocumentParseError`` with a machine-readable ``reason`` so the
worker can count failures by type and decide whether a retry makes sense (it never does
for a corrupt file).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .chunking import Block


class DocumentParseError(Exception):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass
class ParsedDocument:
    source: str
    title: str
    doc_type: str
    pages: int
    blocks: list[Block]
    empty_pages: int
    ocr_pages: int


SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}
MAX_FILE_BYTES = 50 * 1024 * 1024

_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}
_PAGE_NUMBER = re.compile(r"^\s*(page\s*)?\d{1,3}(\s*(of|/)\s*\d{1,3})?\s*$", re.I)
_HEADING_KEYWORDS = re.compile(
    r"^(section|part|chapter|schedule|clause|article|annexure|appendix|endorsement|memorandum)\b"
    r"|\b(exclusions?|conditions?|definitions?|coverage|cover|benefits?|claims?( procedure)?|"
    r"interpretation|operative clause|preamble|limits? of liability|eligibility|"
    r"arbitration|general provisions?|table of benefits|insuring clause)\s*:?\s*$",
    re.I,
)
# Keywords strong enough to be a heading even with a trailing colon ("General Exclusions:").
# Weaker ones ("Geographical coverage:") are defined-term labels in these wordings.
_STRONG_HEADING = re.compile(
    r"\b(exclusions?|conditions?|definitions?|benefits|table of benefits|claim documentation|"
    r"claims? procedure|uniform provisions)\s*:\s*$",
    re.I,
)
# The policy-wording template introduces each cover as "<Cover name>:" followed by
# "What It Covers?", and its exclusions as "Exclusions - <cover>: What It Does Not Cover?".
_EXCLUSION_HEADING = re.compile(r"^exclusions?\s*-", re.I)
_CASE_HEADING = re.compile(r"^in case of\b.{3,60}:$", re.I)  # claim procedures: "In Case of Fire Policy Claims:"
_COVERS_INTRO = re.compile(r"^what it covers?\b", re.I)
_SECTION_NOISE = re.compile(r"\s*what it (does not )?covers?\s*\??\s*$", re.I)
# Known non-content lines in this dataset (e.g. a PDF editor's trial watermark).
_NOISE = [
    re.compile(r"This PDF document was edited with Icecream PDF Editor\.?", re.I),
    re.compile(r"Upgrade to PRO to remove watermark\.?", re.I),
]
_NUMBERED_HEADING = re.compile(
    r"^((section|part)\s+)?([IVXLC]+|\d{1,2}(\.\d{1,2})?)[.)\-:]?\s+[A-Z0-9][A-Za-z0-9 ,&/'()\-]{2,70}:?$"
)


def doc_type_from_name(name: str) -> str:
    n = name.lower()
    if "motor" in n:
        return "motor"
    if "home" in n:
        return "home"
    if "personal-accident" in n or "accident" in n:
        return "personal_accident"
    if "domestic" in n and "travel" in n:
        return "travel_domestic"
    if "travel" in n or "countries" in n or "schedule" in n:
        return "travel_international"
    return "other"


def title_from_name(name: str) -> str:
    stem = Path(name).stem.replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", stem).strip()


def normalise(text: str) -> str:
    for lig, rep in _LIGATURES.items():
        text = text.replace(lig, rep)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-").replace(" ", " ").replace("­", "")
    text = re.sub(r"[•●▪‣]", "-", text)  # bullets -> "-"
    return text


def _looks_like_sentence(s: str) -> bool:
    """A numbered *list item* whose first line wrapped, not a numbered heading.

    "1. The Insured confirms that the premium has been paid" (OCR line break) vs.
    "2. Emergency Accidental Medical Hospitalization (reimbursement only)": headings are short or
    mostly capitalised; sentences are long and mostly lower-case.
    """
    words = [w for w in re.sub(r"^((section|part)\s+)?\S+\s+", "", s, flags=re.I).split() if any(c.isalpha() for c in w)]
    if len(words) <= 7:
        return False
    capitalised = sum(1 for w in words if w.lstrip("(\"'")[:1].isupper())
    return capitalised / len(words) < 0.5


def is_heading(line: str) -> bool:
    """Heuristic section-heading detector (works on OCR text too, where fonts are unknown).

    A heading is short and either mostly upper-case ("GENERAL EXCLUSIONS"), numbered
    ("SECTION II - LIABILITY ..."), or a short keyword phrase ("General Exclusions").
    Defined terms such as "Deductible:" are deliberately *not* headings: treating every
    definition as a section would fragment the glossary into tiny chunks.
    """
    s = line.strip()
    if not (3 <= len(s) <= 90) or s.endswith((",", ";", ".")) or len(s.split()) > 12:
        return False
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 4:
        return False
    if _EXCLUSION_HEADING.match(s) and s[0].isupper():
        return True
    upper_ratio = sum(c.isupper() for c in letters) / len(letters)
    # Two or more words: a single upper-case token is usually a defined term ("WE/US/OUR:").
    if upper_ratio > 0.8 and len({w.lower() for w in s.split()}) >= 2 and len(letters) >= 5:
        return True
    if _NUMBERED_HEADING.match(s):
        return not _looks_like_sentence(s)
    if len(s.split()) > 6 or not s[0].isupper():
        return False
    if s.endswith(":"):
        return bool(_STRONG_HEADING.search(s) or _CASE_HEADING.match(s))
    return bool(_HEADING_KEYWORDS.search(s))


def is_cover_title(line: str, next_line: str | None) -> bool:
    """A "<Cover name>:" label directly followed by "What It Covers?" (the wording template)."""
    s = line.strip()
    return (
        next_line is not None
        and s.endswith(":")
        and 3 <= len(s) <= 90
        and len(s.split()) <= 10
        and s[0].isupper()
        and bool(_COVERS_INTRO.match(next_line.strip()))
    )


def section_name(heading: str) -> str:
    s = _SECTION_NOISE.sub("", heading)
    s = re.sub(r"(\s*-\s*){2,}", " - ", s)  # "Exclusions - - Baggage" -> "Exclusions - Baggage"
    s = re.sub(r"\s+", " ", s).strip(" :-")
    if s.isupper():
        s = s.title()
        # Keep Roman numerals upper-case: "Section Ii" -> "Section II"
        s = re.sub(r"(?<![A-Za-z])([IVX][ivx]+)(?![A-Za-z])", lambda m: m.group(1).upper(), s)
    return s[:120]


def is_latin_text(text: str, min_ratio: float = 0.6) -> bool:
    """False for paragraphs mostly in another script (the dataset has Urdu complaint pages
    whose extracted text is scrambled right-to-left glyphs; the corpus and questions are English)."""
    letters = [c for c in text if c.isalpha()]
    arabic = sum("؀" <= c <= "ۿ" for c in letters)
    if arabic >= 3 and arabic / len(letters) > 0.1:
        return False  # Urdu fragments, often mixed with an e-mail address on the same line
    if len(letters) < 10:
        return True
    return sum(c.isascii() for c in letters) / len(letters) >= min_ratio


def _page_text_runs(page) -> list[tuple[float, float, float, float, str]]:
    """Positioned text runs from pdfium's text layer, converted to top-left origin."""
    height = page.get_height()
    textpage = page.get_textpage()
    try:
        runs = []
        for i in range(textpage.count_rects()):
            left, bottom, right, top = textpage.get_rect(i)
            text = textpage.get_text_bounded(left, bottom, right, top)
            if text and text.strip() == "�":  # bullet glyph without a unicode mapping
                text = "- "
            if text and text.strip():
                runs.append((left, height - top, right, height - bottom, text))
        return runs
    finally:
        textpage.close()


def _extract_pages_pdf(path: Path) -> tuple[list[str], int]:
    """Text per page via pypdfium2 (PDFium, Apache-2.0/BSD) with OCR for image-only pages.

    Born-digital pages and OCR'd pages both go through ``ocr.lines_to_text`` so line and
    paragraph reconstruction is identical for the two kinds of page.
    """
    import pypdfium2 as pdfium

    from .ocr import file_sha256, lines_to_text, ocr_pdfium_page

    try:
        doc = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as exc:
        msg = str(exc).lower()
        if "password" in msg or "security" in msg:
            raise DocumentParseError("encrypted_pdf", "PDF is password protected") from exc
        raise DocumentParseError("corrupt_pdf", f"cannot open PDF: {exc}") from exc
    try:
        if len(doc) == 0:
            raise DocumentParseError("empty_pdf", "PDF has no pages")
        file_hash = ""
        pages, ocr_pages = [], 0
        for i in range(len(doc)):
            page = doc[i]
            try:
                try:
                    text = lines_to_text(_page_text_runs(page))
                except pdfium.PdfiumError as exc:
                    raise DocumentParseError("corrupt_pdf", f"cannot read page {i + 1}: {exc}") from exc
                if len(text.strip()) < 20:  # no text layer: scanned page
                    file_hash = file_hash or file_sha256(path)
                    ocr = ocr_pdfium_page(page, file_hash, i + 1)
                    if ocr:
                        text, ocr_pages = ocr, ocr_pages + 1
                pages.append(text)
            finally:
                page.close()
        return pages, ocr_pages
    finally:
        doc.close()


def _repeated_lines(pages: list[str], threshold: float = 0.4) -> set[str]:
    """Running headers/footers: short lines that occur on many pages."""
    if len(pages) < 4:
        return set()
    counts: Counter[str] = Counter()
    for p in pages:
        lines = {ln.strip() for ln in p.splitlines() if 0 < len(ln.strip()) <= 80}
        counts.update(lines)
    return {ln for ln, c in counts.items() if c / len(pages) >= threshold}


def clean_page(text: str, drop: set[str]) -> list[str]:
    """Return cleaned paragraphs for one page."""
    text = normalise(text)
    for pattern in _NOISE:
        text = pattern.sub("", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line breaks
    paragraphs = []
    for raw in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in raw.splitlines()]
        lines = [ln for ln in lines if ln and ln not in drop and not _PAGE_NUMBER.match(ln)]
        if not lines:
            continue
        paragraphs.append(lines)
    out = []
    for lines in paragraphs:
        # Keep a heading on its own line; join wrapped body lines with spaces.
        buf: list[str] = []
        for ln in lines:
            if is_heading(ln):
                if buf:
                    out.append(" ".join(buf))
                    buf = []
                out.append(ln)
            else:
                buf.append(ln)
        if buf:
            out.append(re.sub(r"\s+", " ", " ".join(buf)).strip())
    return [p for p in out if p and is_latin_text(p)]


def parse_document(path: str | Path) -> ParsedDocument:
    path = Path(path)
    if not path.is_file():
        raise DocumentParseError("not_found", f"file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentParseError("unsupported_type", f"unsupported file type '{suffix}'")
    size = path.stat().st_size
    if size == 0:
        raise DocumentParseError("empty_file", "file is empty")
    if size > MAX_FILE_BYTES:
        raise DocumentParseError("too_large", f"file exceeds {MAX_FILE_BYTES // (1024 * 1024)} MiB")

    if suffix == ".pdf":
        with path.open("rb") as fh:
            if fh.read(5) != b"%PDF-":
                raise DocumentParseError("corrupt_pdf", "missing %PDF- header")
        pages, ocr_pages = _extract_pages_pdf(path)
    else:
        pages, ocr_pages = [path.read_text(encoding="utf-8", errors="replace")], 0

    drop = _repeated_lines(pages)
    blocks: list[Block] = []
    section: str | None = None
    empty = 0
    flat: list[tuple[int, str]] = []
    for page_no, page_text in enumerate(pages, start=1):
        paras = clean_page(page_text, drop)
        if not paras:
            empty += 1
        flat.extend((page_no, para) for para in paras)
    for i, (page_no, para) in enumerate(flat):
        nxt = flat[i + 1][1] if i + 1 < len(flat) else None
        if is_heading(para) or is_cover_title(para, nxt):
            section = section_name(para)
            # Keep the heading text in the chunk too: it carries meaning ("Exclusions").
        blocks.append(Block(text=para, page=page_no, section=section))

    if not blocks:
        raise DocumentParseError("no_text", "no extractable text (scanned PDF without OCR?)")
    return ParsedDocument(
        source=path.name,
        title=title_from_name(path.name),
        doc_type=doc_type_from_name(path.name),
        pages=len(pages),
        blocks=blocks,
        empty_pages=empty,
        ocr_pages=ocr_pages,
    )
