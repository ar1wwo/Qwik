# `run.sh` — Qwik launcher

Interactive launcher for the Qwik pipeline (Wikipedia → Qdrant). It prepares the Python environment, downloads and verifies a Wikipedia dump, runs WikiExtractor, and starts the ingestor.

> **Related:** the ingestor itself is documented in [`ingest.py.md`](ingest.py.md).

## Table of contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Control flow](#control-flow)
- [Environment variables](#environment-variables)
- [First-run setup](#first-run-setup)
- [Menu steps](#menu-steps)
  - [1. Download the dump](#1-download-the-dump)
  - [2. Extract with WikiExtractor](#2-extract-with-wikiextractor)
  - [3 and 4. Run the ingestor](#3-and-4-run-the-ingestor)
- [Files and folders created](#files-and-folders-created)
- [Troubleshooting](#troubleshooting)
- [Notes and limitations](#notes-and-limitations)

## Overview

`run.sh` is a single-file Bash script (`set -euo pipefail`) that wraps the three stages of the pipeline:

```mermaid
flowchart LR
    A["1. Download dump<br/>(dumps.wikimedia.org)"] --> B["2. Extract<br/>(WikiExtractor)"]
    B --> C["3/4. Ingest<br/>(ingest.py)"]
    C --> D[("Qdrant")]
```

It also owns the one-time environment setup, so CPU and NVIDIA GPU installs never get mixed in the same virtual environment.

## Requirements

| Requirement | Notes |
|---|---|
| **bash 4+** | The script uses `${var,,}` lowercase expansion, which the default macOS bash 3.2 does not support. |
| **Python 3.10+** | `python3` must be on `PATH`. Setup checks the version. |
| **curl or wget** | Used for downloads. The script exits if neither exists. |
| **A SHA-1 tool** | One of `sha1sum`, `shasum` or `python3`. |
| **Qdrant server** | Reachable from the machine running the ingestor (default `http://127.0.0.1:6333`). |
| `lbzip2` or `pbzip2` *(optional)* | Parallel decompression during extraction. `lbzip2` is preferred. |
| NVIDIA driver and `nvidia-smi` *(GPU mode)* | CUDA 13 build expects driver 580+. CUDA 12 build targets drivers 525–579. |

## Quick start

```bash
chmod +x run.sh
./run.sh          # first run: choose CPU or NVIDIA, creates .venv and installs packages
./run.sh          # menu appears: choose 1 (download)
./run.sh          # choose 2 (extract)
./run.sh          # choose 3 (GPU ingest) or 4 (CPU ingest)
```

> [!IMPORTANT]
> **Each invocation performs one menu action and then exits.** Run `./run.sh` once per step.

Already have WikiExtractor output? Skip steps 1 and 2 and point the ingestor at it with `INPUT_PATH` or the directory prompt.

## Usage

```text
./run.sh [cpu|gpu]
./run.sh -h | --help
```

The optional argument is only used during **first-run setup**, where it pre-selects the device and skips the prompt.

| Accepted values | Meaning |
|---|---|
| `cpu`, `c`, `1` | CPU install |
| `gpu`, `nvidia`, `cuda`, `n`, `g`, `2` | NVIDIA GPU install |

Any other value exits with `Unknown argument`.

## Control flow

```mermaid
flowchart TD
    S(["./run.sh"]) --> H{"help flag?"}
    H -- yes --> U["Print usage, exit"]
    H -- no --> F{"setup_state.json exists?"}
    F -- no --> I["First-run setup"]
    F -- yes --> N["Skip setup"]
    I --> M["Show banner and menu"]
    N --> M
    M --> A1["1 Download dump"]
    M --> A2["2 Extract"]
    M --> A3["3 Ingest (GPU)"]
    M --> A4["4 Ingest (CPU)"]
    M --> A5["5 Exit"]
```

If `setup_state.json` exists but `.venv` is missing, the script stops and tells you to delete `setup_state.json` and re-run.

## Environment variables

All variables are optional.

| Variable | Default | Description |
|---|---|---|
| `VENV_DIR` | `<script dir>/.venv` | Virtual environment location. |
| `INPUT_PATH` | `<script dir>/sanitized` | Where WikiExtractor writes and where the ingestor reads. |
| `TEMPLATES_FILE` | `<script dir>/templates` | WikiExtractor template cache. Created automatically on the first extraction. |
| `NO_TEMPLATES` | `0` | Set to `1` to skip template expansion. Much faster, but dates, units and similar text will be missing from articles. |
| `ALLOW_UNVERIFIED_DUMP` | `0` | Set to `1` to continue when the SHA-1 list cannot be fetched or has no matching entry. |
| `WORKER_PROCESSES_OVERRIDE` | `nproc - 2` (min. 1) | Number of WikiExtractor worker processes. |
| `CUDA_SERIES` | `13` | `13` (driver 580+) or `12` (driver 525–579). Any other value aborts GPU setup. |
| `WIKI_PROJECT` | `enwiki` | Wikimedia dump project code. The embedding model and section filters are English-only. |
| `INGEST_ARGS` | *(empty)* | Extra flags passed to `ingest.py`, e.g. `"--gpus 0 --collection wiki2 -y"`. Intentionally unquoted so several flags work. |
| `QDRANT_URL`, `QDRANT_IP`, `QDRANT_PORT`, `QDRANT_SCHEME`, `QDRANT_API_KEY`, `COLLECTION_NAME` | unset | Passed through to the ingestor. See [`ingest.py.md`](ingest.py.md#configuration). |

**Fixed values inside the script**

| Constant | Value |
|---|---|
| WikiExtractor version | `3.1.0` (pinned) |
| Download user agent | `text-ingest-setup/1.0 (local research pipeline)` |
| Dump URL | `https://dumps.wikimedia.org/<WIKI_PROJECT>/latest/<WIKI_PROJECT>-latest-pages-articles.xml.bz2` |

**Derived thread counts** (from `nproc`)

- `WORKER_PROCESSES = nproc - 2`, because WikiExtractor also runs a reader and a reducer process.
- `HALF_THREADS = nproc / 2` (min. 1), used for the parallel decompressor. Entering a worker count at the extraction prompt recalculates it.

## First-run setup

Runs when `setup_state.json` does not exist.

1. **Pick the device** from the argument, or prompt `1) CPU  2) NVIDIA`.
2. **Check Python** is 3.10 or newer.
3. **GPU only:** print GPU name, driver version and memory via `nvidia-smi` (a warning, not an error, if it is missing).
4. **Create the virtual environment** and upgrade `pip`, `wheel` and `setuptools`.
5. **Install packages**, first removing the conflicting variant:

   | Device | Removed | Installed |
   |---|---|---|
   | CPU | `fastembed-gpu`, `onnxruntime-gpu` | `fastembed`, `onnxruntime`, `qdrant-client`, `wikiextractor==3.1.0` |
   | GPU, CUDA 13 | `fastembed`, `onnxruntime` | `fastembed-gpu`, `onnxruntime-gpu[cuda,cudnn]`, `qdrant-client`, `wikiextractor==3.1.0` |
   | GPU, CUDA 12 | `fastembed`, `onnxruntime` | `fastembed-gpu`, `onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27`, `qdrant-client`, `wikiextractor==3.1.0` |

6. **Verify imports.** In GPU mode, setup fails unless `CUDAExecutionProvider` appears in the onnxruntime providers.
7. **Write `setup_state.json`:**

   ```json
   {
     "first_run_completed": true,
     "device": "gpu",
     "cuda_series": "13",
     "completed_at": "2026-12-17T10:00:00+01:00"
   }
   ```

   *(Example values.)*

> [!TIP]
> The virtual environment holds either the CPU or the GPU build, never both. **To switch device**, delete `setup_state.json` and run `./run.sh` again.

## Menu steps

| Choice | Action |
|---|---|
| 1 | Download the dump |
| 2 | Extract with WikiExtractor |
| 3 | Run the ingestor in GPU mode |
| 4 | Run the ingestor in CPU mode |
| 5 | Exit |

### 1. Download the dump

- Saves to `dumps/<WIKI_PROJECT>-latest-pages-articles.xml.bz2`.
- If a dump already exists, you are asked whether to re-download (default **N**). Answering no still runs the download routine, which resumes or confirms the existing file.
- Uses `curl -fL -C -` (resumable) with 5 retries and a 5-second delay, or the equivalent `wget -c`.

**Checksum verification**

1. Fetches `<project>-latest-sha1sums.txt`.
2. Selects entries named `<project>-<YYYYMMDD>-pages-articles.xml.bz2` and takes the newest by sorted name.
3. Compares SHA-1 values.

| Outcome | Result |
|---|---|
| Match | Continues. |
| Mismatch | Exits, printing expected and actual hashes, and tells you to remove the file and retry. |
| Checksum list unavailable, or no matching entry | Exits, unless `ALLOW_UNVERIFIED_DUMP=1`, which continues with a warning. |

### 2. Extract with WikiExtractor

- May prompt for worker threads (default `nproc - 2`). Prompts only appear when stdin is a terminal.
- Output goes to `INPUT_PATH` using WikiExtractor's default `<doc id url title>` format, which is what [`ingest.py`](ingest.py.md#input-format-and-parsing) parses. WikiExtractor writes nested folders of files; the ingestor walks them recursively.

**Templates**

Unless `NO_TEMPLATES=1`, `--templates <file>` is always passed. If the file does not exist yet, WikiExtractor runs a slow, **single-core pre-pass** over the whole dump and saves the result. Later runs reuse it.

**Decompression**

| Condition | Command |
|---|---|
| Templates file exists (or templates disabled) **and** `lbzip2` installed | `lbzip2 -dc -n <HALF_THREADS> dump \| python -m wikiextractor.WikiExtractor - ...` |
| Same, with only `pbzip2` installed | `pbzip2 -dc -p<HALF_THREADS> dump \| python -m wikiextractor.WikiExtractor - ...` |
| Otherwise | `python -m wikiextractor.WikiExtractor dump ...` (reads the `.bz2` directly) |

If no parallel decompressor is installed, the script prints a tip to install `lbzip2` (e.g. `sudo apt install lbzip2`).

### 3 and 4. Run the ingestor

1. Prompts for the input directory (default `INPUT_PATH`) and an optional Qdrant API key. Both prompts are skipped when stdin is not a terminal. A blank key keeps any existing `QDRANT_API_KEY`, or leaves it unset.
2. Runs:

   ```bash
   INPUT_PATH="$INPUT_PATH" python ingest.py --device <gpu|cpu> --input "$INPUT_PATH" $INGEST_ARGS
   ```

`ingest.py` then asks for the Qdrant host, port and collection name unless they are already set through environment variables or `INGEST_ARGS` (for example with `-y`).

```bash
# Pass extra flags through the launcher
INGEST_ARGS="--gpus 0 --collection wiki2 -y" ./run.sh
```

## Files and folders created

| Path (next to the script) | Purpose |
|---|---|
| `.venv/` | Python virtual environment (override with `VENV_DIR`). |
| `setup_state.json` | Marks first-run setup as complete; records device and CUDA series. |
| `dumps/` | Downloaded `.xml.bz2` dump. |
| `sanitized/` | WikiExtractor output; default ingest input (override with `INPUT_PATH`). |
| `templates` | WikiExtractor template cache (override with `TEMPLATES_FILE`). |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `bad substitution` | bash older than 4. Install a newer bash and run the script with it. |
| `Unknown argument: ...` | The first argument is not one of the accepted device values. |
| `setup is recorded ... but .venv is missing` | Delete `setup_state.json` and re-run `./run.sh`. |
| `Python 3.10+ required` | Install a newer Python and make sure `python3` points to it. |
| `CUDAExecutionProvider not found in onnxruntime` | GPU packages did not install correctly. Check the driver, `CUDA_SERIES`, and re-run setup (delete `setup_state.json`). |
| `Unsupported CUDA_SERIES` | Use `13` or `12`. |
| `neither curl nor wget is installed` | Install one of them. |
| `SHA-1 checksum mismatch` | Corrupt or partial download. Delete the file under `dumps/` and run step 1 again. |
| `could not download ...sha1sums` / `no ...pages-articles.xml.bz2 entry found` | Wikimedia may still be generating the dump. Retry later, or set `ALLOW_UNVERIFIED_DUMP=1`. |
| `dump not found at ...` | Run step 1 before step 2. |
| Extraction shows low CPU use | Expected during the first-run template pre-pass, which is single-core. |
| `ingestor script not found` | `ingest.py` must sit in the same folder as `run.sh`. |

## Notes and limitations

- **One action per run.** There is no loop back to the menu after a step finishes.
- **English oriented.** `WIKI_PROJECT` can point at another Wikimedia project, but the default embedding model and the ingestor's section filters are English.
- **Prompts need a terminal.** When stdin is not a TTY, prompts are skipped and defaults or environment variables are used. If the menu input closes (EOF), the script exits.
- **API key handling.** The key is entered at a prompt (or taken from `QDRANT_API_KEY`) and exported to the ingestor's environment. `ingest.py` has no command-line flag for it.
- **GPU/CPU choice at ingest time** (menu 3 vs 4) is independent of the packages installed. Choosing GPU ingest with the CPU build installed makes `ingest.py` exit with an explanatory message.
