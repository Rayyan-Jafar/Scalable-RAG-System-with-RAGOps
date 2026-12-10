# 2. Offline pipeline — ingestion and indexing

Goal (brief §3.1): load and parse documents, clean them, chunk them, embed the chunks with an
open-source model, store vectors and metadata (document, page, section) in Qdrant, index new
documents without disturbing the online pipeline, prevent duplicates, and handle and log failures.

## 2.1 Components

| Piece | File | What it does |
|---|---|---|
| Ingestion API | `services/ingestion/app/api.py` | Upload endpoint, directory scan, job status, stats, delete |
| Job queue | `services/ingestion/app/jobqueue.py` | Reliable Redis queue (BLMOVE), retries, dead-letter list, job status hash |
| Worker | `services/ingestion/app/worker.py` | Consumer loop, per-document lock, retry policy, metrics |
| Pipeline | `services/ingestion/app/pipeline.py` | hash → dedup → parse → chunk → embed → upsert |
| Parser | `services/ingestion/app/parsing.py` | PDF text extraction, cleaning, section detection, typed errors |
| OCR | `services/ingestion/app/ocr.py` | OCR for scanned pages, layout reconstruction, cache |
| Chunker | `services/ingestion/app/chunking.py` | Token-aware chunking with overlap |
| CLI | `services/ingestion/app/cli.py` | Direct indexing (experiments), `inspect` to debug parsing/chunking |

```mermaid
flowchart TD
    A["PDF / TXT / MD"] --> B{"valid?<br/>type, size, %PDF- header"}
    B -- no --> X1["failed: unsupported_type / empty_file / too_large / corrupt_pdf"]
    B -- yes --> H["SHA-256 of bytes = doc_hash"]
    H --> D{"Qdrant: points with doc_hash<br/>== chunk_total?"}
    D -- yes --> DUP["duplicate: skip (no new vectors)"]
    D -- "no / partial" --> P["pypdfium2 text runs per page"]
    P --> T{"text layer?"}
    T -- "no (scanned)" --> O["OCR at 300 dpi<br/>RapidOCR, cached per page"]
    T -- yes --> C
    O --> C["clean: unicode, de-hyphenate, watermark,<br/>page numbers, running headers, non-Latin"]
    C --> S["detect section headings<br/>attach section to each paragraph"]
    S --> K["token-aware chunks<br/>size 512, overlap 10%"]
    K --> EM["embed in batches of 32<br/>title + section header + text"]
    EM --> U["upsert, deterministic ids, wait=true"]
    U --> OK["indexed"]
```

## 2.2 Parsing and cleaning

**Extraction.** `pypdfium2` (Python bindings to PDFium, the PDF engine in Chrome) returns
the page's text runs with their positions. It is a C++ library (~10–50 ms per page), its
licence is permissive (Apache-2.0/BSD-3; PyMuPDF is AGPL) and the wheel is ~3 MB. The runs
are rebuilt into lines and paragraphs by the **same** `ocr.lines_to_text` routine used for OCR
output, so born-digital and scanned pages reach the cleaner with identical structure.

**Scanned pages (OCR).** Three of the five policy PDFs (home, motor, personal accident) have
no text layer — they are scans. A page with less than 20 characters of extractable text is
rendered at 300 dpi and run through **RapidOCR** (PaddleOCR detection + recognition models on
ONNX Runtime). Why RapidOCR rather than Tesseract:

* it is a pure `pip` install, so the *same* engine and models run on a laptop, in the Docker
  image and in CI — experiments and production produce the same text;
* ONNX Runtime is already in the stack for the embedding models.

OCR can be switched off with `OCR_ENGINE=none` (image-only pages are then counted as empty).

OCR returns lines with bounding boxes. `ocr.lines_to_text` rebuilds reading order (sort by
vertical centre, merge boxes on one baseline) and paragraphs (a vertical gap larger than
~0.9× the median line height, or a list marker such as `(1)` / `a)`, starts a new paragraph).
OCR is the slowest step (seconds per page), so results are cached by
`(file hash, page, engine, dpi)` on a volume shared by all workers.

**Measured on the corpus** (RapidOCR 3.10.1, PP-OCRv6 small models, 300 dpi, laptop CPU, one
process; run on 2026-12-09):

| document | pages | OCR pages | characters | parse time |
|---|---|---|---|---|
| Home-Insurance-Policy-Wording.pdf | 14 | 14 | 32,875 | 182 s |
| Motor-Insurance-Policy-Wording.pdf | 3 | 3 | 17,296 | 71 s |
| Personal-Accident-Insurance-Policy-Wording.pdf | 3 | 3 | 9,335 | 50 s |
| the 6 text-layer PDFs | 51 | 0 | 105,623 | 0.1–1.1 s each |

That's about **13–24 s per scanned page** (dense motor pages are the slowest), against
milliseconds for a text-layer page. OCR is the bottleneck of the offline pipeline, which is
why its results are cached and why ingestion scales with workers. Once cached, re-indexing
the whole corpus (for example for a chunking experiment) takes about a minute, all of it
embedding.

Quality, checked by reading the output against the page images: running text, numbered
clauses, `Rs.` amounts and the motor depreciation table (`0-6 Months 05% … Older than 60
Months 60%`, in row order) come through correctly. Known OCR artifacts: words glued together
in some all-caps headings (`CONSTRUCTIONWARRANTIES`, `IMPACTDAMAGE`), occasional character
confusions (`T0` for `TO`, `Gection` for `Section`), and a garbled letterhead line. They don't
affect retrieval of clause text; the glued headings only make some section labels less pretty.

**Cleaning** (`parsing.clean_page`):
* Unicode normalisation (NFKC, ligatures `ﬁ → fi`, smart quotes, bullets → `-`);
* re-join words hyphenated across a line break (`ex-\npenses → expenses`);
* drop page numbers (`3`, `Page 3 of 9`) and running headers/footers (short lines that repeat
  on ≥ 40% of pages);
* drop known noise: this dataset contains a PDF-editor trial watermark line;
* drop non-Latin paragraphs: the domestic travel PDF has two Urdu complaint-procedure pages
  whose text layer extracts as scrambled right-to-left glyphs; the corpus and the questions are
  English, so these paragraphs would only add noise to retrieval.

**Section detection** (`parsing.is_heading`): short lines that are mostly upper-case
("GENERAL EXCLUSIONS"), numbered ("SECTION II - …") or short keyword phrases
("General Exclusions"). Defined terms such as `Deductible:` are deliberately *not* treated as
sections — otherwise every glossary entry would become its own tiny chunk. The current
section is attached to every following paragraph and stored with each chunk, which is what
makes citations like "Home policy, p. 4, Burglary And Housebreaking" possible.

**Typed failures.** Every rejection raises `DocumentParseError(reason=...)`:
`unsupported_type`, `empty_file`, `too_large`, `corrupt_pdf`, `encrypted_pdf`, `empty_pdf`,
`no_text`, `no_chunks`. The reason is logged, stored in the job status and counted in
`rag_ingestion_failures_total{reason}`; permanent failures are never retried.

## 2.3 Chunking

Chunk sizes are measured in **tokens of the embedding model's own tokenizer** (WordPiece for
bge-small). The model truncates input at 512 tokens, and LLM context is budgeted in tokens,
so characters or words would be the wrong unit.

Algorithm (`chunking.Chunker`):
1. Paragraph blocks longer than the chunk size are split on sentence boundaries; a single
   over-long sentence is split on token boundaries (last resort).
2. Units are packed greedily up to `chunk_size`.
3. When a chunk closes, the next one starts with the last `overlap` tokens' worth of whole
   sentences from the previous chunk (10% by default), so a fact on a boundary is retrievable
   from either side.
4. A section change starts a new chunk once the current one holds ≥ 25% of `chunk_size` —
   chunks rarely straddle sections (accurate `section` metadata), yet runs of tiny sections are
   still packed together.
5. A tiny tail (< 20 tokens) is folded into the previous chunk if it fits.

**Contextual header.** The text that is *embedded* is `"<title> | <section>\n<chunk text>"`;
the payload stores the raw chunk. A chunk like "…is not covered" says nothing about *which*
policy on its own — the header puts that context into the vector. (Toggle:
`EMBED_WITH_HEADER`.)

**Chunk size vs. the 512-token model limit.** With 1,024-token chunks the embedding model
sees only the first 512 tokens; the rest is still sent to the LLM as context but does not
influence retrieval. This is one of the trade-offs measured in the experiments
([06-evaluation.md](06-evaluation.md)).

## 2.4 Embedding

The worker calls the embedding service (`POST /embed`, batches of 32, dense + sparse). The
same service embeds queries, which guarantees identical model weights and preprocessing on
both sides. The only difference is the query instruction prefix bge models were trained with
for short queries ("Represent this sentence for searching relevant passages: "), applied by
the model wrapper for `kind="query"`.

## 2.5 Duplicate prevention and idempotency

* **Identity = content.** `doc_hash = sha256(file bytes)`. A renamed copy is still a duplicate.
* **Deterministic point ids.** `uuid5(doc_hash, chunk_config, chunk_index)`; re-indexing writes
  the same ids, so even two workers racing on the same file cannot create duplicates.
* **Completeness check.** Each point stores `chunk_total`. A document counts as indexed only if
  `count(points with doc_hash) == chunk_total`. A half-indexed document (worker killed mid-way)
  is re-processed and completed rather than skipped forever.
* **Per-document lock.** `SET ingest:lock:<hash> NX EX 600` so two workers don't waste time on
  the same file; the second re-queues the job and then finds it already indexed.

## 2.6 Queue, workers and failure handling

* Producers `LPUSH`; a worker atomically moves a job to its own processing list with
  `BLMOVE` — a job is always stored somewhere, never only "in flight" in memory.
* On restart a worker (same hostname under Compose) moves its leftover processing jobs back to
  the queue.
* **Orphan sweep.** A worker that never comes back (scaled down, or a Kubernetes pod, whose
  name changes on every restart) would otherwise strand its in-flight jobs. Each worker
  refreshes `ingest.jobs:alive:<worker>` every 10 s (TTL 30 s). Once a minute, any live worker
  moves the processing lists of workers whose heartbeat has expired back onto the queue.
  `LMOVE` is atomic per job, so two workers sweeping at once still move each job exactly once.
* **Locking.** A per-document lock (`ingest:lock:<content hash>`, TTL 10 min) stops two workers
  from indexing the same file at the same time. The job that loses the race is requeued
  without counting as a failed attempt.
* **Transient errors** (embedding service down, Qdrant unavailable) → retry with exponential
  backoff (2, 4, … s, ≤ 30 s), up to `MAX_ATTEMPTS=3`, then the job goes to a dead-letter list.
* **Permanent errors** (corrupt PDF etc.) → `status=failed` with a reason; the worker continues.
* Unknown exceptions are caught and counted; the consumer loop itself can never die from a bad
  document.

## 2.7 Indexing without interrupting the online pipeline

* The API only stores the file and enqueues — an upload burst cannot slow queries.
* Workers are separate containers with their own CPU limits.
* Qdrant applies upserts while serving searches (segment-based storage with copy-on-write
  optimisation); there is no "rebuild" step and no downtime.
* The embedding service is shared; during a large indexing burst it can be scaled up
  temporarily, and the reliability test `online_during_ingestion` measures query success rate
  and latency while new documents are indexed.

## 2.8 Configuration

| Variable | Default | Meaning |
|---|---|---|
| `CHUNK_SIZE` | 512 | tokens per chunk |
| `CHUNK_OVERLAP` | 0.10 | overlap as a fraction of chunk size |
| `EMBED_BATCH` | 32 | texts per embedding request |
| `EMBED_WITH_HEADER` | true | prefix title + section to the embedded text |
| `OCR_ENGINE` / `OCR_DPI` | rapidocr / 300 | OCR engine and render resolution |
| `MAX_ATTEMPTS` | 3 | retries for transient failures |
| `AUTO_SCAN_ON_START` | true | enqueue `data/raw` at startup (idempotent thanks to dedup) |
| `WORKER_CONCURRENCY` | 1 | documents in parallel per worker container |
| `INGESTION_WORKERS` | 2 | worker containers |

## 2.9 Metrics and logs

`rag_ingestion_documents_total{status}`, `rag_ingestion_chunks_total` (throughput = rate),
`rag_ingestion_failures_total{reason}`, `rag_ingestion_document_seconds{stage}`
(parse/embed/upsert/total), `rag_ingestion_queue_depth`, `rag_ingestion_jobs_in_progress`.
Log events: `job_enqueued`, `document_indexed` (chunks, pages, OCR pages, timings),
`document_duplicate_skipped`, `document_rejected` (reason), `job_transient_failure_retrying`,
`job_dead_lettered`.
