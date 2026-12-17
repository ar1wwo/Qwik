# `ingest.py` — Qwik ingestor

Embeds extracted Wikipedia text and loads it into [Qdrant](https://qdrant.tech/). One script serves CPU and NVIDIA GPU runs (`--device cpu|gpu|auto`) and is designed to be **safely resumable**.

> **Related:** the launcher that sets up the environment, downloads and extracts the dump is documented in [`Launcher.md`](Launcher.md).

## Table of contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Configuration](#configuration)
  - [Qdrant target](#qdrant-target)
  - [Command-line flags](#command-line-flags)
  - [Environment variables](#environment-variables)
  - [Performance defaults](#performance-defaults)
- [Device selection](#device-selection)
- [Input format and parsing](#input-format-and-parsing)
  - [Sections](#sections)
  - [Chunking](#chunking)
- [Qdrant data model](#qdrant-data-model)
- [Embedding backends](#embedding-backends)
- [Resume safety](#resume-safety)
- [Pipeline internals](#pipeline-internals)
- [Logging and exit codes](#logging-and-exit-codes)
- [Recipes](#recipes)
- [Troubleshooting](#troubleshooting)
- [Notes and limitations](#notes-and-limitations)
- [Code map](#code-map)

## Overview

```mermaid
flowchart LR
    F[("WikiExtractor<br/>output files")] --> P["Parser thread<br/>parse + chunk + batch"]
    P --> Q[["Bounded queue"]]
    Q --> M["Main loop"]
    M --> E1["Primary embedder<br/>CPU or 1 process per GPU"]
    M -. "when GPUs saturated" .-> E2["CPU assist<br/>(GPU mode only)"]
    E1 --> U["Upsert thread pool<br/>(retries)"]
    E2 --> U
    U --> D[("Qdrant")]
    U --> C["Committer<br/>ordered, confirmed only"]
    C --> S[("ingest_state.json")]
```

| Stage | What happens |
|---|---|
| **Parse** | Reads `<doc>` blocks, splits articles into sections, skips boilerplate sections. |
| **Chunk** | Cuts sections into ~1,800-character chunks with 250 characters of overlap and a context header. |
| **Embed** | Runs [fastembed](https://github.com/qdrant/fastembed) (default `BAAI/bge-small-en-v1.5`) on CPU or one process per GPU. |
| **Upsert** | Writes vectors and payloads to Qdrant with deterministic UUIDv5 IDs, retrying on failure. |
| **Commit** | Advances the resume cursor only after Qdrant confirms a batch, strictly in order. |

## Requirements

- **Python 3.10+**
- Python packages: `numpy`, `qdrant-client`, and either `fastembed` + `onnxruntime` (CPU) or `fastembed-gpu` + `onnxruntime-gpu[cuda,cudnn]` (GPU). [`run.sh`](run.sh.md#first-run-setup) installs the right set.
- A reachable Qdrant server (default `http://127.0.0.1:6333`).
- **GPU mode:** an NVIDIA driver, `nvidia-smi`, and an onnxruntime build that exposes `CUDAExecutionProvider`.
- Input: WikiExtractor output in its default `<doc id="..." url="..." title="...">` format.

## Quick start

```bash
source .venv/bin/activate

# CPU
python ingest.py --device cpu --input sanitized

# GPU (all visible GPUs)
python ingest.py --device gpu --input sanitized
```

If you omit host, port or collection and run from a terminal, the script prompts for them. Add `-y` to never prompt.

## Configuration

Every setting resolves in this order:

> **command-line flag → environment variable → interactive prompt → default**

Prompts appear only when stdin is a terminal **and** `-y` was not given. The model name is never prompted.

### Qdrant target

- If `--url` or `QDRANT_URL` is set, it is used as is. `--url :memory:` uses an in-memory client, useful for tests.
- Otherwise the URL is built from:
  - host: `--host`, `QDRANT_IP`, prompt, default `127.0.0.1`
  - port: `--port`, `QDRANT_PORT`, prompt, default `6333` (digits only, else exit)
  - scheme: `QDRANT_SCHEME`, default `http`
  - IPv6 hosts are wrapped in brackets automatically.
- The API key is read **only** from `QDRANT_API_KEY`. There is no flag for it.
- Client timeout: 120 seconds.

### Command-line flags

| Flag | Default | Description |
|---|---|---|
| `--device {auto,cpu,gpu}` | `auto` (env `QWIK_DEVICE`) | Embedding device. |
| `--gpus` | all visible | Comma-separated GPU indices, e.g. `0,1`. |
| `--no-cpu-assist` | off | GPU mode: never use the CPU as a helper. |
| `--url` | – | Full Qdrant URL, e.g. `https://qdrant.example.com:6333`. |
| `--host` | `127.0.0.1` | Qdrant host. |
| `--port` | `6333` | Qdrant port. |
| `--collection` | `wikipedia` | Collection name. |
| `--input`, `--input-dir` | `<script dir>/sanitized` | Directory (or a single file) of WikiExtractor output. |
| `--model` | `BAAI/bge-small-en-v1.5` | fastembed model name. |
| `--chunk-chars` | `1800` | Maximum characters per chunk body. |
| `--chunk-overlap` | `250` | Overlap between consecutive chunks, in characters. |
| `--upsert-batch` | per device | Points per Qdrant upsert. |
| `--embed-batch` | per device | Texts per embedding call. |
| `--upload-workers` | per device | Parallel upsert threads. |
| `--queue-depth` | per device | Parsed batches buffered ahead of the embedder. |
| `--state-file` | `<script dir>/ingest_state.json` | Resume state location. |
| `--log-file` | `<script dir>/ingest.log` | Log location. |
| `--reset` | off | Ignore saved progress and start from the first file. |
| `--force-resume` | off | Resume even if the saved state has no or a different fingerprint. |
| `-y`, `--yes` | off | Never prompt; use flags, environment and defaults. |
| `--defer-index` | off | Disable HNSW while loading and rebuild when finished. |
| `--vectors-on-disk` | off | Store full-precision vectors on disk (new collections only). |
| `--index-fields` | none | Comma-separated payload fields to index as keyword, e.g. `title,doc_id`. |
| `--fake-embeddings` | off | Pipeline smoke test with random deterministic vectors. **Not for real data.** |

### Environment variables

| Variable | Equivalent | Notes |
|---|---|---|
| `QDRANT_URL` | `--url` | Takes precedence over host/port/scheme. |
| `QDRANT_IP` | `--host` | |
| `QDRANT_PORT` | `--port` | |
| `QDRANT_SCHEME` | – | `http` (default) or `https`. Only used when no full URL is given. |
| `QDRANT_API_KEY` | – | Only way to provide the API key. |
| `COLLECTION_NAME` | `--collection` | |
| `INPUT_PATH` | `--input` | |
| `MODEL_NAME` | `--model` | |
| `GPU_DEVICE_IDS` | `--gpus` | |
| `QWIK_DEVICE` | `--device` | Default for the flag. |
| `CUDA_VISIBLE_DEVICES` | – | Read to discover GPUs when `--gpus` is not set (`-1` entries ignored). Workers set it to their own GPU id. |
| `ORT_LOG_SEVERITY_LEVEL` | – | Defaults to `3` to quiet onnxruntime logging. |

### Performance defaults

`total` is the CPU count and `half = max(1, total // 2)`. The flags `--upsert-batch`, `--embed-batch`, `--upload-workers` and `--queue-depth` override these.

| Setting | CPU | GPU |
|---|---|---|
| Upsert batch | 256 | 512 |
| Embed batch | 64 | 256 |
| CPU embed batch (assist) | 64 | 64 |
| Upload workers | 4 | `half` |
| Queue depth | 4 | 16 |
| ONNX threads, primary CPU embedder | `total` | `half` |
| CPU assist workers | 0 | `max(1, half // 2)` |
| CPU assist threads | `total` | `half` |

## Device selection

| Request | Behaviour |
|---|---|
| `--device cpu` | CPU path. |
| `--device gpu` | Requires GPUs **and** a CUDA-enabled onnxruntime. Exits with a clear message if `nvidia-smi` finds none or `CUDAExecutionProvider` is missing. |
| `--device auto` | Uses GPUs only if both GPUs and CUDA are detected; otherwise logs `No usable CUDA setup detected - using the CPU path`. |

GPU ids come from `--gpus`, then `CUDA_VISIBLE_DEVICES`, then `nvidia-smi`. With `--fake-embeddings` the CUDA checks are skipped.

## Input format and parsing

`--input` accepts a directory (walked recursively, files sorted by relative path) or a single file. The stable ordering is what makes the resume cursor meaningful.

Each file is read as UTF-8 (undecodable bytes ignored) and scanned for blocks of the form:

```text
<doc id="12" url="https://en.wikipedia.org/wiki?curid=12" title="Example">
...article text...
</doc>
```

A file with no `<doc>` blocks is skipped with a warning.

### Sections

For each article, `parse_sections`:

1. Drops empty lines and a leading line that repeats the title.
2. Treats a short first line (under 120 characters, at most 12 words, not ending in a period) as a **subtitle**.
3. Detects headings in one of two modes:
   - **Marker mode:** if any line starts with `Section::::`, only those explicit markers count.
   - **Heuristic mode** (`is_heading`): a line of at most 90 characters and 1–10 words, ending in a single period, starting with an uppercase letter or digit, containing no `;` or `:`, none of a list of common sentence words (pronouns, auxiliaries, common past-tense verbs), and no longer past-tense (`-ed`) word after the first word.
4. Puts text before the first heading in a section called **Summary**.
5. Skips sections named: `see also`, `references`, `external links`, `further reading`, `notes`, `citations`.
6. Keeps a section only if its cleaned text is at least **60 characters**.
7. Cleans text by removing `[[update]]`, empty parentheses and repeated spaces.

Articles that yield no chunks are counted as `empty_docs` in the final log line.

### Chunking

Each section body is cut into windows of up to `--chunk-chars` characters:

- A window ends at the last newline in its **second half** if there is one;
- otherwise at the last `. ` in its second half;
- otherwise at the hard limit.

The next window starts `--chunk-overlap` characters before the previous end, always advancing by at least one character.

Every chunk is prefixed with a context header, and **the header is part of the embedded text**:

```text
Article: <title> (<subtitle>) | Section: <section>
<chunk text>
```

The header is not counted toward `--chunk-chars`, so embedded text is slightly longer than the limit.

## Qdrant data model

**Point ID**

```text
uuid5(NAMESPACE, "<relative file>|<doc_id>|<section>|<chunk position in file>")
```

The same input always yields the same ID, so re-sending a batch overwrites rather than duplicates. The namespace is the standard DNS UUID namespace.

**Payload fields**

| Field | Content |
|---|---|
| `doc_id` | Article id from the `<doc>` tag. |
| `url` | Article URL from the `<doc>` tag. |
| `title` | Cleaned article title. |
| `section` | Section name (`Summary` for the lead). |
| `text` | Chunk text including the context header. |

**Collection creation** (only if it does not exist)

- Cosine distance; vector size taken from the model (fastembed lookup, then the supported-models list, then a one-text probe).
- INT8 scalar quantization held in RAM (`always_ram=True`).
- Full-precision vectors on disk if `--vectors-on-disk`.
- HNSW disabled at creation if `--defer-index`.

If the collection already exists with a different vector size, the run exits and asks for a different collection name or the matching model.

**Payload indexes.** Each name in `--index-fields` gets a keyword index.

**Deferred indexing.** With `--defer-index`, HNSW is set to `m=0` before loading. When all files finish, it is set to `m=16` and Qdrant builds the index in the background. If the run stops early, a warning says the index stays disabled until a later run completes (or you re-enable it manually).

**Upserts** use `wait=True` and are retried up to **5 times** with exponential backoff (2 s base, doubling, capped at 60 s, with ±25% jitter). After the final failure the batch is marked failed and progress stops at that batch.

## Embedding backends

| Backend | Description |
|---|---|
| **CPU** | One fastembed model in a thread pool (1 worker, capacity 2) using the configured ONNX thread count. |
| **GPU** | A spawned process pool with **one worker per GPU**. Each worker claims a GPU id, sets `CUDA_VISIBLE_DEVICES`, loads the model with `CUDAExecutionProvider`, and **fails loudly if the session is not actually on CUDA** rather than silently running on CPU. Capacity is two in-flight batches per GPU. |
| **CPU assist** | GPU mode only. A second CPU model that takes batches when every GPU slot is busy and at least two batches are queued. Disable with `--no-cpu-assist`. |
| **Fake** | `--fake-embeddings`. Unit-length 384-dimension vectors seeded from a hash of the text. No model download. A warning is logged that the collection must not be used for real search. |

If a GPU worker process dies, the run stops with an error pointing at CUDA/cuDNN loading problems.

## Resume safety

This is the central design goal of the script.

### State file

`ingest_state.json` holds the resume cursor and a fingerprint:

```json
{
  "file_idx": 12,
  "next_chunk_in_file": 4096,
  "total_ingested": 1234567,
  "fingerprint": "a1b2c3d4e5f60718",
  "updated_at": "2026-12-17T10:30:00"
}
```

*(Example values.)* It is written atomically (temporary file, `fsync`, then `os.replace`), so a crash cannot leave a half-written file.

### Ordered commit

- Each batch gets a sequence number.
- The cursor advances only across a **contiguous run of batches confirmed stored** in Qdrant.
- A failed or still-running batch holds back everything after it.
- Empty file-boundary markers are committed through the same ordered stream.
- At the end an internal check confirms every dispatched batch was committed.

### Resuming

On restart the ingestor re-parses the file at `file_idx` and skips chunks before `next_chunk_in_file`. Batches that were stored but not yet recorded are simply sent again, which is harmless because IDs are deterministic.

### Fingerprint

A SHA-256 (first 16 hex characters) over:

- parser version (`PARSER_VERSION`, currently `2`)
- model name (or `fake`)
- `--chunk-chars` and `--chunk-overlap`
- collection name
- every input file's relative path and size

If progress exists and the fingerprint differs, the run refuses to start.

> [!NOTE]
> Bump `PARSER_VERSION` in the code whenever parsing or chunking changes in a way that shifts chunk positions.

The run also refuses to start when:

- the state has progress but **no fingerprint** (written by an older version), or
- the state records ingested chunks but the **collection did not exist** and had to be created.

### Overrides

| Flag | Effect |
|---|---|
| `--reset` | Ignore saved progress and start at file 0. Existing points are overwritten in place. |
| `--force-resume` | Skip the fingerprint checks. Can skip or duplicate data. |

> [!WARNING]
> Use `--force-resume` only when you are certain the model, chunk settings, collection and input files are unchanged.

## Pipeline internals

```mermaid
sequenceDiagram
    participant Parser as Parser thread
    participant Main as Main loop
    participant Emb as Embedder
    participant Up as Upsert pool
    participant Qd as Qdrant
    participant Com as Committer
    Parser->>Main: batch (seq, chunks, cursor) via queue
    Main->>Emb: embed texts
    Emb-->>Main: vectors
    Main->>Up: submit upsert (waits for a free upload slot)
    Up->>Qd: upsert(wait=True, retries)
    Qd-->>Up: stored
    Up->>Com: complete(seq, cursor, n)
    Com->>Com: advance cursor over contiguous seqs, save state
```

- **Backpressure.** The queue is bounded by `queue_depth`, and a semaphore limits in-flight upserts to `upload_workers * 2`.
- **Dispatch.** The main loop keeps the primary embedder at capacity. It uses the CPU assist backend only when the primary is full and at least two batches are waiting.
- **Failure handling.** An upsert failure is recorded by the committer; the main loop raises on its next iteration. A parser exception is forwarded through the queue and re-raised.
- **Shutdown.** On success, upserts are drained before completeness is asserted. On failure, pending work is cancelled. The state file is always saved at the end, and it only ever contains confirmed progress.

## Logging and exit codes

- **Console:** INFO and above, to stdout, with a short time stamp.
- **Log file:** DEBUG and above, appended across runs, with thread names and per-upsert timings. If the file cannot be opened, the script logs to the console only.

| Tag | Meaning |
|---|---|
| `[parse]` | Folder and file progress, docs and chunks per file. |
| `[embed:<label>]` | Batch number, chunks stored, throughput, embed time, queue fill, source files. `<label>` is `cpu`, `cpu-assist` or `gpu:<id>`. |
| `[upsert]` | Retries and final failures. |
| `[worker]` | GPU worker readiness and active providers. |
| `[done]` | Totals for the run and average throughput. |

| Exit code | Meaning |
|---|---|
| `0` | Finished, or everything was already completed according to the state file. |
| `1` | Unhandled failure (logged with a traceback). |
| `130` | Interrupted with Ctrl+C. State holds only confirmed progress; re-run to resume. |
| other | `SystemExit` with a message for configuration problems (bad port, missing input path, fingerprint mismatch, and so on). |

## Recipes

All commands assume the virtual environment is active (`source .venv/bin/activate`).

**CPU run against local Qdrant**

```bash
python ingest.py --device cpu --input sanitized
```

**GPU run on two specific GPUs, non-interactive, custom collection**

```bash
python ingest.py --device gpu --gpus 0,1 --collection wiki2 --input sanitized -y
```

**Remote Qdrant with an API key**

```bash
export QDRANT_API_KEY=your-key
python ingest.py --url https://qdrant.example.com:6333 --collection wikipedia -y
```

**Fast bulk load with indexing afterwards and filterable fields**

```bash
python ingest.py --device gpu --defer-index --vectors-on-disk --index-fields title,doc_id -y
```

**Start over in a fresh collection**

```bash
python ingest.py --reset --collection wikipedia_v2 -y
```

**Smoke test without a model download.** Use a separate state file so test progress never blocks a real run:

```bash
python ingest.py --fake-embeddings --url :memory: --state-file /tmp/smoke_state.json --input sample_dir -y
```

## Troubleshooting

| Symptom or message | Likely cause and fix |
|---|---|
| `--device gpu: no NVIDIA GPUs found` | `nvidia-smi` failed or `CUDA_VISIBLE_DEVICES` is empty. Fix the driver or variable, or use `--device cpu`. |
| `onnxruntime has no CUDAExecutionProvider` | CPU packages are installed. Delete `setup_state.json`, run `./run.sh`, and choose NVIDIA. Check CUDA/cuDNN versions and `CUDA_SERIES`. |
| `model loaded but is running on [...], not CUDA` | The CUDA provider did not initialise in the worker. Check CUDA/cuDNN installation. |
| `A GPU worker process died` | CUDA or cuDNN failed to load in a worker. Read the `[worker]` output above the error. |
| `State fingerprint mismatch` | Model, chunk settings, collection or input files changed. Use `--reset` (ideally with a fresh `--collection`), or `--force-resume` if nothing relevant changed. |
| `has progress but no fingerprint` | State file from an older version. Use `--reset`, or `--force-resume` if settings are unchanged. |
| `collection ... did not exist` | State says data was ingested but the collection is gone. Use `--reset` to re-ingest. |
| `has vector size X, but model produces Y` | Collection was built with a different model. Use another collection name or the original model. |
| `no <doc> blocks found - file skipped` | Input is not WikiExtractor default output (for example JSON). Re-extract with default settings. |
| `[upsert] giving up` | Qdrant unreachable or rejecting batches after 5 attempts. Fix the server and re-run; progress stops at the failed batch. |
| `Input path not found` | Wrong `--input` or `INPUT_PATH`. Run extraction first. |
| `Invalid Qdrant port` | Port must be digits only. |
| `Could not read state file` | State file is corrupt. Fix or delete it, or run with `--reset`. |
| `Embedder returned N vectors for M chunks` | Internal consistency check failed. Re-run; if it persists, check the model and fastembed version. |

## Notes and limitations

- **English oriented.** The default model and the skipped section names are English.
- **Fingerprint uses file size, not content.** A modified input file with the same size would not be detected.
- **Resuming re-parses the current file** from its start to locate the cursor, so very large files cost some parse time on every restart.
- **Heading detection is heuristic** unless `Section::::` markers are present. Unusual formatting can merge or split sections.
- **Chunk length excludes the header.** The context header adds characters beyond `--chunk-chars`.
- **`--fake-embeddings` collections are not searchable in any meaningful way.** Use a throwaway collection and state file.
- **API key via environment only.** There is no command-line flag.

## Code map

| Constant | Value |
|---|---|
| `PARSER_VERSION` | `2` |
| `DEFAULT_MODEL` | `BAAI/bge-small-en-v1.5` |
| `DEFAULT_COLLECTION` | `wikipedia` |
| `UUID_NAMESPACE` | `6ba7b810-9dad-11d1-80b4-00c04fd430c8` (DNS namespace) |
| `FAKE_DIM` | `384` |
| `UPSERT_RETRIES` | `5` |
| `RETRY_BASE_SLEEP` | `2.0` seconds |

| Component | Responsibility |
|---|---|
| `Config`, `Tuning`, `build_tuning` | Settings and per-device performance defaults. |
| `parse_args`, `config_from_args`, `ask` | Flag, environment and prompt resolution. |
| `load_state`, `save_state`, `compute_fingerprint` | State persistence and fingerprinting. |
| `Committer` | Ordered, confirmed-only cursor advancement. |
| `parse_sections`, `is_heading`, `make_chunks` | Article parsing and chunking. |
| `iter_chunks`, `iter_batches`, `producer` | Resumable chunk and batch production on the parser thread. |
| `FakeEmbedder`, `CpuBackend`, `GpuBackend` | Embedding backends. |
| `resolve_device`, `detect_gpu_ids`, `cuda_available` | Device detection. |
| `make_client`, `ensure_collection`, `upsert_with_retry` | Qdrant access. |
| `run_pipeline`, `run`, `main` | Orchestration and entry point. |
