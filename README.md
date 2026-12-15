# Qwik
Wikipedia dump extractor and Qdrant database injector, all in one tool meant to ingest Wikipedia for AI RAG implementation.

## Features

- **Automatic Setup & State Tracking:** `setup_venv.sh` sets up a Python virtual environment, installs CPU or NVIDIA GPU dependencies (`CUDA_SERIES=12` or `13`), pins `WikiExtractor` to `v3.1.0`, downloads the latest Wikimedia dump (`enwiki` by default), and records completion in `setup_state.json`.
- **Interactive Launcher:** Subsequent runs skip initial setup and let you download/re-download dumps, run `WikiExtractor` (with `--templates` stored alongside the script), or launch the Qdrant ingestor.
- **Multi-GPU Support:** `ingest_nvidia.py` spawns one worker process per GPU (`multiprocessing.get_context("spawn")`) with per-worker `CUDA_VISIBLE_DEVICES` isolation, avoiding multi-thread/fork ONNX Runtime conflicts.
- **Contiguous Checkpointing:** Tracks `file_idx`, `next_chunk_in_file`, and `total_ingested` in `ingest_state.json` only after contiguous sequence numbers complete, and uses deterministic UUIDv5 point IDs (`make_point_id`) so interrupted runs resume cleanly.


## Quick Start

### 1. Initial Setup (First Run)

Clone this repo with "git clone"
Run in repo folder in your bash terminal:

```bash
chmod +x run.sh
./run.sh
