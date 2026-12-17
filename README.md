<p align="center">
  <img src="asset/logo.png" alt="Qwik logo" width="180">
</p>

<h1 align="center">Qwik</h1>

<p align="center">
  Wikipedia dump extractor and Qdrant database injector, all in one tool meant to ingest Wikipedia for AI RAG implementation.
</p>

## Features

- **Automatic Setup & State Tracking:** `run.sh` sets up a Python virtual environment, installs CPU or NVIDIA GPU dependencies (`CUDA_SERIES=12` or `13`), downloads the latest Wikimedia dump (`enwiki` by default), and records completion in `setup_state.json`.
- **Interactive Launcher:** Subsequent runs skip initial setup and let you download/re-download dumps, run `WikiExtractor` (with `--templates` stored alongside the script), or launch the Qdrant ingestor.
- **Multi-GPU Support:** `ingest.py` spawns one worker process per GPU with per-worker `CUDA_VISIBLE_DEVICES` isolation, avoiding multi-thread/fork ONNX Runtime conflicts.
- **Contiguous Checkpointing:** Tracks `file_idx`, `next_chunk_in_file`, and `total_ingested` in `ingest_state.json` only after contiguous sequence numbers complete, and uses deterministic UUIDv5 point IDs (`make_point_id`) so interrupted runs resume cleanly.

## GPU Support:
Currently **only NVIDIA GPUs are supported** (via CUDA). AMD, Intel, and Apple Silicon GPUs are not supported at this time. CPU mode is available as a fallback.  
GPU usage is only for embedding with Fastembed, wiki dump **sanitization runs on cpu only**, default model currently used is "BAAI/bge-small-en-v1.5" (384-dim. vectors).

## Quick Start

Clone this repo with `git clone`.

Run in the repo folder in your bash terminal:

```bash
chmod +x run.sh
./run.sh
```

Make sure Qdrant is running and reachable before ingestion ([Quick Start](https://qdrant.tech/documentation/quickstart/)).

## Tested with

- Confirmed running and working on Debian GNU 13.7 (trixie) & confirmed working with CUDA 13.3 & Python 3.13.5.
- Confirmed running on Arch/CachyOS(dec 26) & Python 3.14.10, tested CPU only.
- Ingestion in run test with Wikipedia EN articles took about 2 hours with 2 midrange Ampere GPUs, extraction took about 3 hours with a higher end Ryzen 5000 series CPU.
- Other setups and configuration might differ in behavior/functionality.

## Requirements & Dependencies

- `python3` (3.10+ with venv)
- `git`
- `bash`
- `curl` or `wget`
- `numpy`
- `sha1sum`
- `nvidia-smi` (GPU mode)
- `wikiextractor`
- `qdrant` (server)
- `pip`
- `setuptools`
- `fastembed` (CPU mode)
- `onnxruntime` (CPU mode)
- `fastembed-gpu` (GPU mode)
- `onnxruntime-gpu[cuda,cudnn]` (GPU mode)
- `qdrant-client`

## Docs  

[Launcher](docs/Launcher.md) [Ingestion](docs/Ingest.md) [Wikiextractor](https://github.com/WikiExtractor/wikiextractor/blob/master/README.md) [FastEmbed](https://github.com/qdrant/fastembed/blob/main/README.md) [Qdrant](https://qdrant.tech/documentation/) 

## License

This project is licensed under the **GNU General Public License v3.0** — see the [LICENSE](LICENSE) file for the full text.  

## Credits  

[Wikiextractor by Giuseppe Attardi](https://github.com/attardi/wikiextractor), [FastEmbed by Qdrant](https://github.com/qdrant/fastembed/blob/main)

## AI Disclosure

This project was created with the assistance of **generative AI tools**. AI was used for some code generation, refactoring, documentation, and debugging. AI-assisted output has been reviewed, tested, and curated by the project maintainer.
