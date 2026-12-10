"""Token-aware chunking with overlap.

Why tokens, not characters: the embedding model has a hard input limit (512 WordPiece
tokens for bge-small-en-v1.5) and the LLM context budget is counted in tokens, so chunk
sizes must be measured in the same unit. We count with the embedding model's own
tokenizer, which makes "chunk_size=512" mean exactly what the model will see.

Algorithm
---------
1. The parser yields *blocks* (paragraph-level text with page + section metadata).
2. Blocks longer than ``chunk_size`` are split on sentence boundaries; a single sentence
   longer than ``chunk_size`` is split on token boundaries (last resort).
3. Blocks are packed greedily into chunks of at most ``chunk_size`` tokens.
4. When a chunk is closed, the next chunk starts with the trailing ``overlap`` tokens'
   worth of whole sentences from the previous one, so facts that straddle a boundary are
   retrievable from either side.
5. A section change starts a new chunk once the current chunk holds at least
   ``section_break_ratio`` of ``chunk_size`` (default 25%), so a chunk rarely mixes
   "Exclusions" with "Conditions" and the ``section`` metadata stays accurate for
   citations — while runs of very short sections are still packed together instead of
   becoming dozens of tiny, low-information chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(\"'])|\n+")


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...
    def truncate_tail(self, text: str, max_tokens: int) -> str: ...


class HFTokenCounter:
    """Counts tokens with a Hugging Face ``tokenizers`` tokenizer (no special tokens)."""

    def __init__(self, model_name: str):
        import os

        from tokenizers import Tokenizer  # imported lazily: optional at test time

        path = os.environ.get("TOKENIZER_PATH")
        # Containers load the tokenizer baked into the image; dev machines download it once.
        self.tok = Tokenizer.from_file(path) if path and os.path.isfile(path) else Tokenizer.from_pretrained(model_name)
        self.tok.no_truncation()
        self.tok.no_padding()

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def split_tokens(self, text: str, max_tokens: int) -> list[str]:
        enc = self.tok.encode(text, add_special_tokens=False)
        pieces = []
        for i in range(0, len(enc.offsets), max_tokens):
            window = enc.offsets[i : i + max_tokens]
            pieces.append(text[window[0][0] : window[-1][1]])
        return pieces

    def truncate_tail(self, text: str, max_tokens: int) -> str:
        enc = self.tok.encode(text, add_special_tokens=False)
        if len(enc.ids) <= max_tokens:
            return text
        return text[enc.offsets[-max_tokens][0] :]


class WhitespaceTokenCounter:
    """Fallback approximation (~1.3 WordPiece tokens per English word). Used in tests/offline."""

    RATIO = 1.3

    def count(self, text: str) -> int:
        return int(len(text.split()) * self.RATIO + 0.5)

    def split_tokens(self, text: str, max_tokens: int) -> list[str]:
        words = text.split()
        step = max(1, int(max_tokens / self.RATIO))
        return [" ".join(words[i : i + step]) for i in range(0, len(words), step)]

    def truncate_tail(self, text: str, max_tokens: int) -> str:
        words = text.split()
        keep = max(1, int(max_tokens / self.RATIO))
        return " ".join(words[-keep:])


@lru_cache(maxsize=4)
def get_token_counter(model_name: str) -> HFTokenCounter | WhitespaceTokenCounter:
    try:
        return HFTokenCounter(model_name)
    except Exception as exc:  # no network / tokenizer not cached: degrade, but loudly
        import logging

        logging.getLogger("ingestion.chunking").warning(
            "tokenizer_unavailable_using_approximation", extra={"model": model_name, "error": str(exc)}
        )
        return WhitespaceTokenCounter()


@dataclass
class Block:
    text: str
    page: int
    section: str | None = None


@dataclass
class Chunk:
    text: str
    page: int
    page_end: int
    section: str | None
    token_count: int
    chunk_index: int = 0
    pages: list[int] = field(default_factory=list)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


class Chunker:
    def __init__(self, counter, chunk_size: int = 512, overlap_ratio: float = 0.1, min_chunk_tokens: int = 20,
                 section_break_ratio: float = 0.25):
        if chunk_size < 32:
            raise ValueError("chunk_size must be >= 32 tokens")
        if not 0 <= overlap_ratio < 0.5:
            raise ValueError("overlap_ratio must be in [0, 0.5)")
        self.counter = counter
        self.chunk_size = chunk_size
        self.overlap_tokens = int(chunk_size * overlap_ratio)
        self.min_chunk_tokens = min_chunk_tokens
        self.section_break_tokens = int(chunk_size * section_break_ratio)

    @property
    def config_id(self) -> str:
        return f"c{self.chunk_size}-o{self.overlap_tokens}"

    # A "unit" is a sentence-sized piece that fits within chunk_size on its own.
    def _units(self, block: Block) -> list[tuple[str, int, Block]]:
        n = self.counter.count(block.text)
        if n <= self.chunk_size:
            return [(block.text, n, block)]
        units = []
        for sent in split_sentences(block.text):
            sn = self.counter.count(sent)
            if sn <= self.chunk_size:
                units.append((sent, sn, block))
            else:
                for piece in self.counter.split_tokens(sent, self.chunk_size):
                    units.append((piece, self.counter.count(piece), block))
        return units

    def chunk(self, blocks: list[Block]) -> list[Chunk]:
        chunks: list[Chunk] = []
        current: list[tuple[str, int, Block]] = []
        current_tokens = 0
        n_new = 0  # units in `current` that are not overlap carried over from the previous chunk

        def emit() -> None:
            text = "\n".join(u[0] for u in current).strip()
            pages = sorted({u[2].page for u in current})
            prev = chunks[-1] if chunks else None
            if (current_tokens < self.min_chunk_tokens and prev is not None
                    and prev.token_count + current_tokens <= self.chunk_size):
                # Tiny tail: fold it into the previous chunk instead of storing a useless fragment.
                prev.text = f"{prev.text}\n{text}"
                prev.token_count += current_tokens
                prev.page_end = max(prev.page_end, pages[-1])
                prev.pages = sorted(set(prev.pages) | set(pages))
                return
            chunks.append(Chunk(text=text, page=pages[0], page_end=pages[-1], section=current[0][2].section,
                                token_count=current_tokens, pages=pages))

        def flush(carry_overlap: bool) -> None:
            nonlocal current, current_tokens, n_new
            if n_new > 0:  # a chunk made only of carried overlap is already stored: never re-emit it
                emit()
            if carry_overlap and self.overlap_tokens > 0 and n_new > 0:
                carried: list[tuple[str, int, Block]] = []
                total = 0
                for unit in reversed(current):
                    if total + unit[1] > self.overlap_tokens:
                        break
                    carried.insert(0, unit)
                    total += unit[1]
                if not carried:  # the last sentence alone exceeds the overlap budget: take its tail
                    tail = self.counter.truncate_tail(current[-1][0], self.overlap_tokens)
                    carried = [(tail, self.counter.count(tail), current[-1][2])]
                    total = carried[0][1]
                current, current_tokens = carried, total
            else:
                current, current_tokens = [], 0
            n_new = 0

        prev_section: str | None = None
        for block in blocks:
            if not block.text.strip():
                continue
            if current and block.section != prev_section and current_tokens >= self.section_break_tokens:
                flush(carry_overlap=False)  # no overlap across a section boundary
            prev_section = block.section
            for unit in self._units(block):
                if current_tokens + unit[1] > self.chunk_size and n_new > 0:
                    flush(carry_overlap=True)
                # Carried overlap + this unit may still be too big: drop overlap from the front.
                while current and current_tokens + unit[1] > self.chunk_size:
                    current_tokens -= current[0][1]
                    current.pop(0)
                current.append(unit)
                current_tokens += unit[1]
                n_new += 1
        flush(carry_overlap=False)
        for i, c in enumerate(chunks):
            c.chunk_index = i
        return chunks
