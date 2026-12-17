#!/usr/bin/env python3
#
# Qwik - setup, extract, and ingest Wikipedia dumps into Qdrant.
# Copyright (C) 2026
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Qwik ingestor: embed extracted Wikipedia text and load it into Qdrant.

One script for CPU and NVIDIA GPU runs (``--device cpu|gpu|auto``).

Resume safety
    The resume cursor in ``ingest_state.json`` only advances once the batch
    (and every batch before it) has been *confirmed stored* in Qdrant, and
    never earlier. Point IDs are deterministic (UUIDv5), so re-sending a batch
    after a crash is harmless. The state file also carries a fingerprint of
    everything that makes chunk positions meaningful (parser version, model,
    chunk settings, collection, input file list); resuming with a mismatch is
    refused instead of silently skipping or duplicating data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing as mp
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np

os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")

from qdrant_client import QdrantClient, models  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent

# Bump whenever parsing/chunking changes in a way that alters chunk positions.
PARSER_VERSION = 2

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_COLLECTION = "wikipedia"
UUID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # DNS namespace
FAKE_DIM = 384

UPSERT_RETRIES = 5
RETRY_BASE_SLEEP = 2.0  # seconds, doubled per attempt (+ jitter), capped at 60s

log = logging.getLogger("ingest")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    device: str = "auto"  # auto | cpu | gpu
    gpus: str | None = None  # e.g. "0,1"; default: all visible GPUs
    cpu_assist: bool = True  # GPU mode only: CPU helps when GPUs are saturated
    qdrant_url: str = "http://127.0.0.1:6333"
    api_key: str | None = None
    collection: str = DEFAULT_COLLECTION
    input_path: str = str(BASE_DIR / "sanitized")
    model: str = DEFAULT_MODEL
    chunk_chars: int = 1800
    chunk_overlap: int = 250
    upsert_batch: int | None = None  # None -> per-device default
    embed_batch: int | None = None
    upload_workers: int | None = None
    queue_depth: int | None = None
    state_file: Path = BASE_DIR / "ingest_state.json"
    log_file: Path = BASE_DIR / "ingest.log"
    reset: bool = False
    force_resume: bool = False
    defer_index: bool = False
    vectors_on_disk: bool = False
    index_fields: list[str] = field(default_factory=list)
    fake_embeddings: bool = False


@dataclass
class Tuning:
    upsert_batch: int
    embed_batch: int
    cpu_embed_batch: int
    upload_workers: int
    queue_depth: int
    cpu_threads: int  # ORT threads for the primary CPU embedder
    assist_workers: int
    assist_threads: int


def build_tuning(cfg: Config, device: str) -> Tuning:
    total = os.cpu_count() or 2
    half = max(1, total // 2)
    if device == "gpu":
        t = Tuning(512, 256, 64, half, 16, half, max(1, half // 2), half)
    else:
        t = Tuning(256, 64, 64, 4, 4, total, 0, total)
    if cfg.upsert_batch:
        t.upsert_batch = cfg.upsert_batch
    if cfg.embed_batch:
        t.embed_batch = cfg.embed_batch
    if cfg.upload_workers:
        t.upload_workers = cfg.upload_workers
    if cfg.queue_depth:
        t.queue_depth = cfg.queue_depth
    return t


def _clean(value: str) -> str:
    return value.strip().strip('"').strip("'")


def ask(label: str, default: str, *, cli: str | None, env: str | None, interactive: bool) -> str:
    """Resolve a setting: CLI flag > environment variable > prompt > default."""
    if cli:
        return _clean(str(cli))
    if env and os.environ.get(env):
        return _clean(os.environ[env])
    if not interactive:
        return default
    try:
        raw = _clean(input(f"{label} [{default}]: "))
    except EOFError:
        return default
    return raw or default


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Embed extracted Wikipedia text and ingest it into Qdrant.",
        epilog="Environment: QDRANT_URL, QDRANT_IP, QDRANT_PORT, QDRANT_SCHEME, "
        "QDRANT_API_KEY, COLLECTION_NAME, INPUT_PATH, MODEL_NAME, GPU_DEVICE_IDS.",
    )
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default=os.environ.get("QWIK_DEVICE", "auto"))
    p.add_argument("--gpus", help="Comma-separated GPU indices to use (default: all visible)")
    p.add_argument("--no-cpu-assist", action="store_true", help="GPU mode: never use the CPU as a helper")
    p.add_argument("--url", help="Full Qdrant URL, e.g. https://qdrant.example.com:6333")
    p.add_argument("--host", help="Qdrant host (default 127.0.0.1)")
    p.add_argument("--port", help="Qdrant port (default 6333)")
    p.add_argument("--collection", help=f"Collection name (default {DEFAULT_COLLECTION})")
    p.add_argument(
        "--input",
        "--input-dir",
        dest="input_path",
        help="Directory (or single file) of WikiExtractor output to ingest",
    )
    p.add_argument("--model", help=f"fastembed model (default {DEFAULT_MODEL})")
    p.add_argument("--chunk-chars", type=int, default=1800)
    p.add_argument("--chunk-overlap", type=int, default=250)
    p.add_argument("--upsert-batch", type=int)
    p.add_argument("--embed-batch", type=int)
    p.add_argument("--upload-workers", type=int)
    p.add_argument("--queue-depth", type=int)
    p.add_argument("--state-file", type=Path, default=BASE_DIR / "ingest_state.json")
    p.add_argument("--log-file", type=Path, default=BASE_DIR / "ingest.log")
    p.add_argument("--reset", action="store_true", help="Ignore saved progress and start from the first file")
    p.add_argument(
        "--force-resume",
        action="store_true",
        help="Resume even if the saved state has no/different fingerprint (can skip or duplicate data)",
    )
    p.add_argument("-y", "--yes", action="store_true", help="Never prompt; use flags/env/defaults")
    p.add_argument("--defer-index", action="store_true", help="Disable HNSW while loading, rebuild when finished")
    p.add_argument("--vectors-on-disk", action="store_true", help="Store full-precision vectors on disk (new collections)")
    p.add_argument("--index-fields", default="", help="Comma-separated payload fields to index (e.g. title,doc_id)")
    p.add_argument(
        "--fake-embeddings",
        action="store_true",
        help="Pipeline smoke test: random deterministic vectors, no model download. NOT for real data.",
    )
    return p.parse_args(argv)


def config_from_args(args: argparse.Namespace, interactive: bool | None = None) -> Config:
    if interactive is None:
        interactive = sys.stdin.isatty() and not args.yes
    api_key = os.environ.get("QDRANT_API_KEY") or None

    url = args.url or os.environ.get("QDRANT_URL")
    if url:
        qdrant_url = _clean(url)
    else:
        if interactive:
            print("\n--- Ingestion Target Configuration ---")
        host = ask("Qdrant IP / host", "127.0.0.1", cli=args.host, env="QDRANT_IP", interactive=interactive)
        port = ask("Qdrant port", "6333", cli=args.port, env="QDRANT_PORT", interactive=interactive)
        if not port.isdigit():
            raise SystemExit(f"Invalid Qdrant port: {port!r}")
        scheme = os.environ.get("QDRANT_SCHEME", "http")
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"  # IPv6
        qdrant_url = f"{scheme}://{host}:{port}"

    collection = ask("Qdrant collection name", DEFAULT_COLLECTION, cli=args.collection, env="COLLECTION_NAME", interactive=interactive)
    input_path = ask(
        "Input text directory",
        str(BASE_DIR / "sanitized"),
        cli=args.input_path,
        env="INPUT_PATH",
        interactive=interactive,
    )
    model = ask("Embedding model", DEFAULT_MODEL, cli=args.model, env="MODEL_NAME", interactive=False)
    gpus = args.gpus or os.environ.get("GPU_DEVICE_IDS") or None

    return Config(
        device=args.device,
        gpus=gpus,
        cpu_assist=not args.no_cpu_assist,
        qdrant_url=qdrant_url,
        api_key=api_key,
        collection=collection,
        input_path=input_path,
        model=model,
        chunk_chars=args.chunk_chars,
        chunk_overlap=args.chunk_overlap,
        upsert_batch=args.upsert_batch,
        embed_batch=args.embed_batch,
        upload_workers=args.upload_workers,
        queue_depth=args.queue_depth,
        state_file=args.state_file,
        log_file=args.log_file,
        reset=args.reset,
        force_resume=args.force_resume,
        defer_index=args.defer_index,
        vectors_on_disk=args.vectors_on_disk,
        index_fields=[f.strip() for f in args.index_fields.split(",") if f.strip()],
        fake_embeddings=args.fake_embeddings,
    )


# ---------------------------------------------------------------------------
# Logging, formatting helpers
# ---------------------------------------------------------------------------


def setup_logging(log_file: Path) -> None:
    """Console shows INFO and up; the log file also keeps DEBUG (per-upsert timings)."""
    log.setLevel(logging.DEBUG)
    log.propagate = False
    log.handlers.clear()

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    log.addHandler(console)

    try:
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    except OSError as exc:
        log.warning("Could not open log file %s (%s) - logging to console only", log_file, exc)
        return
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s"))
    log.addHandler(fh)


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def human_time(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def rel_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def folder_label(folder: Path, root: Path) -> str:
    r = rel_path(folder, root)
    return "(root)" if r == "." else r


def describe_sources(sources: list[Path], root: Path) -> str:
    first = rel_path(sources[0], root)
    if len(sources) == 1:
        return first
    return f"{first} -> {rel_path(sources[-1], root)} ({len(sources)} files)"


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------


def blank_state() -> dict:
    return {"file_idx": 0, "next_chunk_in_file": 0, "total_ingested": 0, "fingerprint": None}


def load_state(path: Path) -> dict:
    if not path.exists():
        return blank_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "file_idx": int(data.get("file_idx", 0)),
            "next_chunk_in_file": int(data.get("next_chunk_in_file", 0)),
            "total_ingested": int(data.get("total_ingested", 0)),
            "fingerprint": data.get("fingerprint"),
        }
    except Exception as exc:
        raise SystemExit(
            f"Could not read state file {path} ({exc!r}). Fix or delete it, or run with --reset."
        ) from exc


def save_state(state: dict, path: Path) -> None:
    payload = {
        "file_idx": state["file_idx"],
        "next_chunk_in_file": state["next_chunk_in_file"],
        "total_ingested": state["total_ingested"],
        "fingerprint": state.get("fingerprint"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def compute_fingerprint(cfg: Config, files: list[Path], root: Path) -> str:
    h = hashlib.sha256()
    model = "fake" if cfg.fake_embeddings else cfg.model
    h.update(
        f"parser={PARSER_VERSION}|model={model}|chars={cfg.chunk_chars}|"
        f"overlap={cfg.chunk_overlap}|collection={cfg.collection}|".encode()
    )
    for f in files:
        h.update(f"{rel_path(f, root)}:{f.stat().st_size}\n".encode())
    return h.hexdigest()[:16]


def make_point_id(rel_file: str, doc_id: str, section: str, chunk_idx_in_file: int) -> str:
    key = f"{rel_file}|{doc_id}|{section}|{chunk_idx_in_file}"
    return str(uuid.uuid5(UUID_NAMESPACE, key))


class Committer:
    """Advances the resume cursor strictly in order, and only for confirmed upserts.

    Each batch gets a sequence number. ``complete`` is called when that batch is
    stored in Qdrant (or immediately for empty file-boundary markers). The cursor
    moves forward only across a contiguous run of completed sequence numbers, so a
    failed or still-running batch holds back everything after it.
    """

    def __init__(self, state: dict, state_file: Path):
        self.state = state
        self.state_file = state_file
        self._lock = threading.Lock()
        self._pending: dict[int, tuple[tuple[int, int], int]] = {}
        self.next_seq = 0
        self.stored = 0  # points confirmed stored during this run
        self.error: BaseException | None = None

    def complete(self, seq: int, cursor: tuple[int, int], n_points: int) -> None:
        with self._lock:
            self._pending[seq] = (cursor, n_points)
            advanced = False
            while self.next_seq in self._pending:
                (file_idx, chunk_idx), count = self._pending.pop(self.next_seq)
                self.state["file_idx"] = file_idx
                self.state["next_chunk_in_file"] = chunk_idx
                self.state["total_ingested"] += count
                self.stored += count
                self.next_seq += 1
                advanced = True
            if advanced:
                save_state(self.state, self.state_file)

    def fail(self, exc: BaseException) -> None:
        with self._lock:
            if self.error is None:
                self.error = exc
                log.error("[upsert] giving up: %r - progress will not advance past this batch", exc)

    def raise_if_failed(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"Upsert to Qdrant failed: {self.error!r}") from self.error

    def save(self) -> None:
        with self._lock:
            save_state(self.state, self.state_file)

    def assert_complete(self, total_seqs: int) -> None:
        with self._lock:
            if self.next_seq != total_seqs or self._pending:
                raise RuntimeError(
                    f"Internal error: {total_seqs} batches dispatched but only {self.next_seq} "
                    f"committed ({len(self._pending)} out of order). State was not advanced past the gap."
                )


# ---------------------------------------------------------------------------
# Wikipedia text parsing and chunking
# ---------------------------------------------------------------------------

DOC_RE = re.compile(
    r'<doc\s+id="(?P<id>[^"]+)"\s+url="(?P<url>[^"]+)"\s+title="(?P<title>[^"]*)">\s*(?P<body>.*?)\s*</doc>',
    re.DOTALL,
)

SKIP_SECTIONS = {
    "see also",
    "references",
    "external links",
    "further reading",
    "notes",
    "citations",
}

SECTION_MARKER = "Section::::"

# Words that essentially only occur in sentences, never in Wikipedia section
# titles. Used to stop short one-line paragraphs ("He died in 1990.") from being
# mistaken for headings. "see" is deliberately absent ("See also" is a heading).
_PROSE_WORDS = frozenset(
    """
    he she it they we you i his her its their him them this that these those who which whom whose
    was were is are am be been being has have had do does did will would can could may might must
    shall should not
    won made took led became began left held gave went got came saw said wrote ran found lost built
    sold bought sent met paid told died born
    """.split()
)


def clean_text(s: str) -> str:
    s = re.sub(r"\[\[update\]\]", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\(\s*[,;]?\s*\)", "", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def is_heading(line: str) -> bool:
    """Heuristic for WikiExtractor headings (short line ending in a period).

    Prefer explicit ``Section::::`` markers when the extractor emits them (see
    parse_sections); this is the fallback for plain output.
    """
    line = line.strip()
    if not line or not line.endswith(".") or line.endswith(".."):
        return False
    if len(line) > 90:
        return False
    text = line[:-1].strip()
    words = text.split()
    if not (1 <= len(words) <= 10):
        return False
    if ";" in text or ":" in text:
        return False
    if not (text[0].isupper() or text[0].isdigit()):
        return False
    lowered = [w.strip(",()\"'").lower() for w in words]
    if any(w in _PROSE_WORDS for w in lowered):
        return False
    # A past-tense verb after the first word ("Smith claimed the title.") means prose.
    if len(words) >= 3 and any(len(w) > 4 and w.endswith("ed") for w in lowered[1:]):
        return False
    return True


def heading_text(line: str, markers_mode: bool) -> str | None:
    if line.startswith(SECTION_MARKER):
        name = line[len(SECTION_MARKER):].strip().rstrip(".").strip()
        return name or None
    if markers_mode:
        return None
    return line[:-1].strip() if is_heading(line) else None


def parse_sections(title: str, raw_body: str):
    """Return (title, subtitle, [(section, text), ...]) or None if the body is empty."""
    lines = [ln.strip() for ln in raw_body.splitlines() if ln.strip()]
    if not lines:
        return None
    markers_mode = any(ln.startswith(SECTION_MARKER) for ln in lines)

    idx = 0
    if lines[idx].lower() == title.lower():
        idx += 1

    subtitle = ""
    if idx < len(lines) and heading_text(lines[idx], markers_mode) is None and len(lines[idx]) < 120:
        if len(lines[idx].split()) <= 12 and not lines[idx].endswith("."):
            subtitle = lines[idx]
            idx += 1

    sections: list[tuple[str, str]] = []
    current_section = "Summary"
    current_paras: list[str] = []

    def flush() -> None:
        if not current_paras:
            return
        if current_section.lower() in SKIP_SECTIONS:
            return
        joined = clean_text("\n".join(current_paras))
        if len(joined) >= 60:
            sections.append((current_section, joined))

    while idx < len(lines):
        line = lines[idx]
        name = heading_text(line, markers_mode)
        if name is not None:
            flush()
            current_paras = []
            current_section = name
        else:
            current_paras.append(line)
        idx += 1

    flush()
    return title, subtitle, sections


def make_chunks(
    doc_id: str,
    url: str,
    title: str,
    subtitle: str,
    sections,
    max_chars: int = 1800,
    overlap: int = 250,
):
    chunks = []
    sub_part = f" ({subtitle})" if subtitle else ""

    for section_name, body in sections:
        header = f"Article: {title}{sub_part} | Section: {section_name}\n"
        start = 0
        while start < len(body):
            end = start + max_chars
            if end < len(body):
                split_pos = body.rfind("\n", start + max_chars // 2, end)
                if split_pos == -1:
                    split_pos = body.rfind(". ", start + max_chars // 2, end)
                if split_pos != -1:
                    end = split_pos + 1

            piece = body[start:end].strip()
            if piece:
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "url": url,
                        "title": title,
                        "section": section_name,
                        "text": header + piece,
                    }
                )
            if end >= len(body):
                break
            start = max(end - overlap, start + 1)

    return chunks


# ---------------------------------------------------------------------------
# Resumable producer
# ---------------------------------------------------------------------------


def iter_chunks(files, root: Path, folder_counts: Counter, stats: dict, start_state: dict,
                chunk_chars: int, chunk_overlap: int):
    """Yield (file_idx, next_file_idx, next_chunk_in_file, source_file, chunk) from the resume point.

    A final ``chunk=None`` item per file marks the file boundary.
    """
    n_files = len(files)
    start_file_idx = start_state["file_idx"]
    start_chunk_idx = start_state["next_chunk_in_file"]
    current_folder = None

    for file_idx in range(start_file_idx, n_files):
        f = files[file_idx]
        stats["current"] = f

        if f.parent != current_folder:
            current_folder = f.parent
            log.info(
                "[parse] ===== folder: %s (%d file(s)) =====",
                folder_label(current_folder, root),
                folder_counts[current_folder],
            )

        skip_chunks = start_chunk_idx if file_idx == start_file_idx else 0
        log.info(
            "[parse] folder %s | file %s (%d/%d, %s)%s",
            folder_label(f.parent, root),
            f.name,
            file_idx + 1,
            n_files,
            human_size(f.stat().st_size),
            f" [resuming at chunk {skip_chunks}]" if skip_chunks else "",
        )

        t0 = time.time()
        content = f.read_text(encoding="utf-8", errors="ignore")
        docs = empty_docs = yielded_in_file = chunk_pos = 0
        rel_file = rel_path(f, root)

        for m in DOC_RE.finditer(content):
            docs += 1
            title = clean_text(m.group("title"))
            parsed = parse_sections(title, m.group("body"))
            produced = 0
            if parsed is not None:
                title, subtitle, sections = parsed
                for chunk in make_chunks(
                    m.group("id"), m.group("url"), title, subtitle, sections, chunk_chars, chunk_overlap
                ):
                    current_pos = chunk_pos
                    chunk_pos += 1
                    produced += 1
                    if current_pos < skip_chunks:
                        continue
                    chunk["id"] = make_point_id(rel_file, chunk["doc_id"], chunk["section"], current_pos)
                    yielded_in_file += 1
                    yield (file_idx, file_idx, chunk_pos, f, chunk)
            if produced == 0:
                empty_docs += 1

        stats["files"] += 1
        stats["docs"] += docs
        stats["empty_docs"] += empty_docs
        if docs == 0:
            log.warning("[parse] %s: no <doc> blocks found - file skipped", rel_file)
        else:
            log.info(
                "[parse] %s done: %s docs -> %s chunks yielded (%d docs yielded no chunks) in %.1fs",
                rel_file,
                f"{docs:,}",
                f"{yielded_in_file:,}",
                empty_docs,
                time.time() - t0,
            )

        yield (file_idx, file_idx + 1, 0, f, None)


def iter_batches(files, root, folder_counts, stats, start_state, upsert_batch, chunk_chars, chunk_overlap):
    """Group chunks into upsert-sized batches, tracking the exact resume cursor."""
    batch: list[dict] = []
    sources: list[Path] = []
    last_cursor = (start_state["file_idx"], start_state["next_chunk_in_file"])

    for file_idx, next_f_idx, next_c_idx, f, chunk in iter_chunks(
        files, root, folder_counts, stats, start_state, chunk_chars, chunk_overlap
    ):
        if chunk is not None:
            batch.append(chunk)
            if not sources or sources[-1] != f:
                sources.append(f)
            last_cursor = (file_idx, next_c_idx)
            if len(batch) == upsert_batch:
                yield batch, sources, last_cursor
                batch, sources = [], []
        else:
            last_cursor = (next_f_idx, 0)
            if batch:
                yield batch, sources, last_cursor
                batch, sources = [], []
            else:
                yield [], [f], last_cursor

    if batch:
        yield batch, sources, last_cursor


def producer(files, root, folder_counts, stats, start_state, q: queue.Queue, stop: threading.Event,
             upsert_batch: int, chunk_chars: int, chunk_overlap: int) -> None:
    def put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    try:
        seq = 0
        for batch, sources, cursor in iter_batches(
            files, root, folder_counts, stats, start_state, upsert_batch, chunk_chars, chunk_overlap
        ):
            if not put((seq, batch, sources, cursor)):
                return
            seq += 1
    except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
        log.error("[parse] failed while parsing %s: %r", stats.get("current"), exc)
        put(exc)
    else:
        put(None)


# ---------------------------------------------------------------------------
# Embedding backends (CPU threads / one process per GPU)
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Deterministic pseudo-embeddings for pipeline smoke tests (no model download)."""

    def __init__(self, dim: int = FAKE_DIM):
        self.dim = dim

    def embed(self, texts, batch_size: int | None = None):
        for t in texts:
            seed = int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "big")
            v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            yield v / (np.linalg.norm(v) or 1.0)


def embed_to_array(model, texts: list[str], batch_size: int) -> np.ndarray:
    vecs = list(model.embed(texts, batch_size=batch_size))
    if not vecs:
        return np.zeros((0, 0), dtype=np.float32)
    return np.asarray(vecs, dtype=np.float32)


def _session_providers(text_embedding) -> list[str] | None:
    """Providers the underlying ONNX session actually uses (None if it can't be inspected)."""
    try:
        return list(text_embedding.model.model.get_providers())
    except Exception:  # noqa: BLE001 - fastembed internals differ between versions
        return None


_WORKER_LABEL: str | None = None
_WORKER_MODEL = None


def _init_gpu_worker(model_name: str, gpu_queue, fake: bool) -> None:
    """Runs once in each spawned worker: claim a GPU, load the model, verify CUDA is really used."""
    global _WORKER_LABEL, _WORKER_MODEL
    try:
        gpu_id = gpu_queue.get(timeout=120)
    except queue.Empty as exc:
        raise RuntimeError("GPU worker could not claim a GPU id") from exc

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")
    _WORKER_LABEL = f"gpu:{gpu_id}"

    if fake:
        _WORKER_MODEL = FakeEmbedder()
        return

    import onnxruntime as ort
    from fastembed import TextEmbedding

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(
            f"{_WORKER_LABEL}: CUDAExecutionProvider is not available in onnxruntime "
            "(install fastembed-gpu / onnxruntime-gpu and check CUDA/cuDNN)."
        )
    model = TextEmbedding(model_name=model_name, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    providers = _session_providers(model)
    if providers is not None and "CUDAExecutionProvider" not in providers:
        raise RuntimeError(
            f"{_WORKER_LABEL}: model loaded but is running on {providers}, not CUDA. "
            "Refusing to run GPU mode on the CPU silently."
        )
    _WORKER_MODEL = model
    print(f"[worker] {_WORKER_LABEL} ready, providers={providers}", flush=True)


def _embed_on_gpu_worker(texts: list[str], batch_size: int) -> tuple[str, np.ndarray]:
    assert _WORKER_MODEL is not None and _WORKER_LABEL is not None
    return _WORKER_LABEL, embed_to_array(_WORKER_MODEL, texts, batch_size)


class CpuBackend:
    def __init__(self, name: str, model, workers: int, capacity: int, batch_size: int):
        self.name = name
        self.capacity = capacity
        self._model = model
        self._batch = batch_size
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)

    def submit(self, texts: list[str]) -> Future:
        return self._pool.submit(self._run, texts)

    def _run(self, texts: list[str]) -> tuple[str, np.ndarray]:
        return self.name, embed_to_array(self._model, texts, self._batch)

    def close(self, cancel: bool) -> None:
        self._pool.shutdown(wait=True, cancel_futures=cancel)


class GpuBackend:
    def __init__(self, model_name: str, gpu_ids: list[str], batch_size: int, fake: bool):
        ctx = mp.get_context("spawn")
        gpu_queue = ctx.Queue()
        for g in gpu_ids:
            gpu_queue.put(g)
        self.name = "gpu"
        self.capacity = max(1, len(gpu_ids)) * 2
        self._batch = batch_size
        self._gpu_queue = gpu_queue  # keep a reference alive
        self._pool = ProcessPoolExecutor(
            max_workers=len(gpu_ids),
            mp_context=ctx,
            initializer=_init_gpu_worker,
            initargs=(model_name, gpu_queue, fake),
        )

    def submit(self, texts: list[str]) -> Future:
        return self._pool.submit(_embed_on_gpu_worker, texts, self._batch)

    def close(self, cancel: bool) -> None:
        self._pool.shutdown(wait=True, cancel_futures=cancel)


def detect_gpu_ids(requested: str | None) -> list[str]:
    if requested:
        return [x.strip() for x in requested.split(",") if x.strip()]
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [x.strip() for x in env.split(",") if x.strip() and x.strip() != "-1"]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [line.strip() for line in out.splitlines() if line.strip().isdigit()]
    except Exception:  # noqa: BLE001
        return []


def cuda_available() -> bool:
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:  # noqa: BLE001
        return False


def resolve_device(cfg: Config) -> tuple[str, list[str]]:
    if cfg.device == "cpu":
        return "cpu", []
    gpu_ids = detect_gpu_ids(cfg.gpus)
    if cfg.fake_embeddings:
        return ("gpu", gpu_ids or ["0"]) if cfg.device == "gpu" else ("cpu", [])
    if cfg.device == "gpu":
        if not gpu_ids:
            raise SystemExit("--device gpu: no NVIDIA GPUs found (nvidia-smi failed or CUDA_VISIBLE_DEVICES is empty).")
        if not cuda_available():
            raise SystemExit(
                "--device gpu: onnxruntime has no CUDAExecutionProvider. Run ./run.sh with the NVIDIA option "
                "(installs fastembed-gpu / onnxruntime-gpu), or use --device cpu."
            )
        return "gpu", gpu_ids
    if gpu_ids and cuda_available():
        return "gpu", gpu_ids
    log.info("No usable CUDA setup detected - using the CPU path")
    return "cpu", []


def get_embedding_dim(cfg: Config) -> int:
    if cfg.fake_embeddings:
        return FAKE_DIM
    from fastembed import TextEmbedding

    try:
        return int(TextEmbedding.get_embedding_size(cfg.model))
    except Exception:  # noqa: BLE001
        pass
    try:
        for m in TextEmbedding.list_supported_models():
            if str(m.get("model", "")).lower() == cfg.model.lower():
                return int(m["dim"])
    except Exception:  # noqa: BLE001
        pass
    log.info("Probing embedding size of %s ...", cfg.model)
    probe = TextEmbedding(model_name=cfg.model, threads=1)
    return len(next(iter(probe.embed(["probe"]))))


def build_backends(cfg: Config, device: str, gpu_ids: list[str], tune: Tuning):
    """Return (primary, assist_or_None)."""
    def load_cpu_model(threads: int):
        if cfg.fake_embeddings:
            return FakeEmbedder()
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=cfg.model, threads=threads)

    if device == "cpu":
        model = load_cpu_model(tune.cpu_threads)
        return CpuBackend("cpu", model, workers=1, capacity=2, batch_size=tune.embed_batch), None

    primary = GpuBackend(cfg.model, gpu_ids, tune.embed_batch, cfg.fake_embeddings)
    assist = None
    if cfg.cpu_assist and tune.assist_workers > 0:
        model = load_cpu_model(tune.assist_threads)
        assist = CpuBackend(
            "cpu-assist", model, workers=tune.assist_workers,
            capacity=tune.assist_workers, batch_size=tune.cpu_embed_batch,
        )
    return primary, assist


# ---------------------------------------------------------------------------
# Qdrant helpers
# ---------------------------------------------------------------------------


def make_client(cfg: Config) -> QdrantClient:
    if cfg.qdrant_url == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(url=cfg.qdrant_url, api_key=cfg.api_key, timeout=120)


def ensure_collection(client: QdrantClient, cfg: Config, dim: int) -> bool:
    """Create the collection if missing. Returns True if it was just created."""
    name = cfg.collection
    if client.collection_exists(name):
        info = client.get_collection(name)
        existing = getattr(info.config.params.vectors, "size", None)
        if existing is not None and existing != dim:
            raise SystemExit(
                f"Collection '{name}' has vector size {existing}, but model {cfg.model} produces {dim}. "
                "Use a different collection name or the matching model."
            )
        log.info("Collection '%s' already exists (points: %s)", name, f"{info.points_count:,}" if info.points_count is not None else "?")
        return False

    log.info("Collection '%s' not found - creating it (dim=%d)", name, dim)
    extra = {}
    if cfg.defer_index:
        extra["hnsw_config"] = models.HnswConfigDiff(m=0)
    client.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(
            size=dim,
            distance=models.Distance.COSINE,
            on_disk=True if cfg.vectors_on_disk else None,
        ),
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
        ),
        **extra,
    )
    return True


def upsert_with_retry(client: QdrantClient, collection: str, points, batch_no: int) -> None:
    for attempt in range(1, UPSERT_RETRIES + 1):
        t0 = time.time()
        try:
            client.upsert(collection_name=collection, points=points, wait=True)
            log.debug("[upsert] batch %d: %d points stored in %.2fs", batch_no, len(points), time.time() - t0)
            return
        except Exception as exc:  # noqa: BLE001
            if attempt == UPSERT_RETRIES:
                raise
            delay = min(60.0, RETRY_BASE_SLEEP * (2 ** (attempt - 1))) * (0.75 + random.random() / 2)
            log.warning(
                "[upsert] batch %d failed (attempt %d/%d): %r - retrying in %.1fs",
                batch_no, attempt, UPSERT_RETRIES, exc, delay,
            )
            time.sleep(delay)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


@dataclass
class Job:
    seq: int
    batch: list[dict]
    sources: list[Path]
    cursor: tuple[int, int]
    backend: object
    t_submit: float


def list_input_files(target: Path) -> tuple[Path, list[Path]]:
    if target.is_file():
        return target.parent, [target]
    files = sorted(
        (f for f in target.rglob("*") if f.is_file()),
        key=lambda p: p.relative_to(target).as_posix(),
    )
    return target, files


def run_pipeline(cfg: Config, client: QdrantClient, files: list[Path], root: Path, state: dict,
                 primary, assist, tune: Tuning) -> int:
    folder_counts = Counter(f.parent for f in files)
    stats = {"files": 0, "docs": 0, "empty_docs": 0, "current": None}
    q: queue.Queue = queue.Queue(maxsize=tune.queue_depth)
    stop = threading.Event()
    threading.Thread(
        target=producer,
        args=(files, root, folder_counts, stats, dict(state), q, stop,
              tune.upsert_batch, cfg.chunk_chars, cfg.chunk_overlap),
        name="parser",
        daemon=True,
    ).start()

    committer = Committer(state, cfg.state_file)
    upsert_pool = ThreadPoolExecutor(max_workers=tune.upload_workers, thread_name_prefix="upsert")
    upload_slots = threading.Semaphore(tune.upload_workers * 2)
    inflight: dict[Future, Job] = {}
    producer_done = False
    total_seqs = 0
    batch_no = 0
    t0 = time.time()
    ok = False

    def on_upsert_done(seq: int, cursor: tuple[int, int], n: int, fut: Future) -> None:
        upload_slots.release()
        if fut.cancelled():
            return
        exc = fut.exception()
        if exc is not None:
            committer.fail(exc)
        else:
            committer.complete(seq, cursor, n)

    def take(timeout: float):
        """Next real batch from the parser, or None. Empty file-boundary markers are committed in order."""
        nonlocal producer_done, total_seqs
        while True:
            try:
                item = q.get(timeout=timeout) if timeout else q.get_nowait()
            except queue.Empty:
                return None
            if item is None:
                producer_done = True
                return None
            if isinstance(item, BaseException):
                raise item
            seq, batch, sources, cursor = item
            total_seqs = max(total_seqs, seq + 1)
            if not batch:
                committer.complete(seq, cursor, 0)
                continue
            return seq, batch, sources, cursor

    def dispatch(backend, item) -> None:
        seq, batch, sources, cursor = item
        fut = backend.submit([c["text"] for c in batch])
        inflight[fut] = Job(seq, batch, sources, cursor, backend, time.time())

    def finish_embed(fut: Future) -> None:
        nonlocal batch_no
        job = inflight.pop(fut)
        try:
            label, vectors = fut.result()
        except BrokenProcessPool as exc:
            raise RuntimeError(
                "A GPU worker process died (see the worker output above; usually CUDA/cuDNN failed to load "
                "or the CUDA provider was unavailable)."
            ) from exc
        if len(vectors) != len(job.batch):
            raise RuntimeError(f"Embedder returned {len(vectors)} vectors for {len(job.batch)} chunks")
        points = [
            models.PointStruct(
                id=chunk["id"],
                vector=vec,
                payload={k: v for k, v in chunk.items() if k != "id"},
            )
            for chunk, vec in zip(job.batch, vectors.tolist(), strict=True)
        ]
        batch_no += 1
        while not upload_slots.acquire(timeout=0.5):
            committer.raise_if_failed()
        uf = upsert_pool.submit(upsert_with_retry, client, cfg.collection, points, batch_no)
        uf.add_done_callback(partial(on_upsert_done, job.seq, job.cursor, len(points)))

        elapsed = max(time.time() - t0, 1e-9)
        log.info(
            "[embed:%s] batch %d (seq %d) | %d chunks | stored %s (state total %s) | %.0f chunks/s | "
            "embed %.2fs | queue %d/%d | from %s",
            label, batch_no, job.seq, len(points),
            f"{committer.stored:,}", f"{state['total_ingested']:,}",
            committer.stored / elapsed, time.time() - job.t_submit,
            q.qsize(), tune.queue_depth, describe_sources(job.sources, root),
        )

    try:
        while True:
            committer.raise_if_failed()

            n_primary = sum(1 for j in inflight.values() if j.backend is primary)
            while not producer_done and n_primary < primary.capacity:
                item = take(0.02)
                if item is None:
                    break
                dispatch(primary, item)
                n_primary += 1

            if assist is not None and not producer_done:
                n_assist = len(inflight) - n_primary
                while (
                    n_assist < assist.capacity
                    and n_primary >= primary.capacity
                    and q.qsize() >= 2
                ):
                    item = take(0)
                    if item is None:
                        break
                    dispatch(assist, item)
                    n_assist += 1

            if inflight:
                done, _ = wait(list(inflight), timeout=0.1, return_when=FIRST_COMPLETED)
                for fut in done:
                    finish_embed(fut)
            elif producer_done:
                break

        upsert_pool.shutdown(wait=True)  # drain: every confirmed batch commits via its callback
        committer.raise_if_failed()
        committer.assert_complete(total_seqs)
        ok = True
    finally:
        stop.set()
        primary.close(cancel=not ok)
        if assist is not None:
            assist.close(cancel=not ok)
        upsert_pool.shutdown(wait=True, cancel_futures=not ok)
        committer.save()  # state only ever holds confirmed progress, so this is always safe

    elapsed = time.time() - t0
    log.info(
        "[done] %s chunks stored this run (%s state total) | %d file(s), %s docs (%s yielded no chunks) | %s | avg %.0f chunks/s",
        f"{committer.stored:,}", f"{state['total_ingested']:,}",
        stats["files"], f"{stats['docs']:,}", f"{stats['empty_docs']:,}",
        human_time(elapsed), committer.stored / max(elapsed, 1e-9),
    )
    return committer.stored


def run(cfg: Config, client: QdrantClient) -> int:
    device, gpu_ids = resolve_device(cfg)
    tune = build_tuning(cfg, device)
    dim = get_embedding_dim(cfg)
    created = ensure_collection(client, cfg, dim)

    if cfg.fake_embeddings:
        log.warning("*** --fake-embeddings: vectors are random placeholders. Do NOT use this collection for real search. ***")

    target = Path(cfg.input_path)
    if not target.exists():
        raise SystemExit(f"Input path not found: {target}")
    root, files = list_input_files(target)
    if not files:
        log.warning("No files found under %s", target)
        return 0

    state = blank_state() if cfg.reset else load_state(cfg.state_file)
    if cfg.reset:
        log.warning("--reset: ignoring saved progress (existing points are overwritten in place; IDs are deterministic)")
    fingerprint = compute_fingerprint(cfg, files, root)
    has_progress = state["file_idx"] > 0 or state["next_chunk_in_file"] > 0

    if has_progress and not cfg.force_resume:
        saved = state.get("fingerprint")
        if saved is None:
            raise SystemExit(
                f"{cfg.state_file} has progress but no fingerprint (written by an older version). Chunk positions "
                "may differ in this version, so resuming could skip or duplicate data. Use --reset (preferably "
                "with a fresh --collection), or --force-resume if you know the settings are unchanged."
            )
        if saved != fingerprint:
            raise SystemExit(
                f"State fingerprint mismatch (saved {saved}, now {fingerprint}): the model, chunk settings, "
                "collection or input files changed since the last run. Use --reset to start over, or "
                "--force-resume to override."
            )
        if created:
            raise SystemExit(
                f"State says {state['total_ingested']:,} chunks were ingested, but collection '{cfg.collection}' "
                "did not exist. Use --reset to re-ingest, or --force-resume to continue anyway."
            )
    state["fingerprint"] = fingerprint

    if state["file_idx"] >= len(files):
        log.info("All %d file(s) already completed according to %s", len(files), cfg.state_file)
        return 0
    save_state(state, cfg.state_file)

    for fld in cfg.index_fields:
        client.create_payload_index(cfg.collection, field_name=fld, field_schema=models.PayloadSchemaType.KEYWORD)
        log.info("Payload index ensured on '%s'", fld)
    if cfg.defer_index:
        client.update_collection(cfg.collection, hnsw_config=models.HnswConfigDiff(m=0))
        log.info("HNSW indexing deferred (m=0) until the run completes")

    total_bytes = sum(f.stat().st_size for f in files)
    log.info(
        "Found %d file(s) in %d folder(s) (%s) under %s | resuming at file %d/%d, chunk %d",
        len(files), len({f.parent for f in files}), human_size(total_bytes), target,
        state["file_idx"] + 1, len(files), state["next_chunk_in_file"],
    )
    log.info(
        "Device: %s%s | embed batch %d, upsert batch %d, upload workers %d, queue %d",
        device, f" (gpus {gpu_ids})" if gpu_ids else "",
        tune.embed_batch, tune.upsert_batch, tune.upload_workers, tune.queue_depth,
    )

    t_model = time.time()
    primary, assist = build_backends(cfg, device, gpu_ids, tune)
    log.info("Embedder ready in %.1fs%s", time.time() - t_model,
             " (GPU workers load on first use)" if device == "gpu" else "")

    stored = run_pipeline(cfg, client, files, root, state, primary, assist, tune)

    if cfg.defer_index and state["file_idx"] >= len(files):
        client.update_collection(cfg.collection, hnsw_config=models.HnswConfigDiff(m=16))
        log.info("HNSW indexing re-enabled (m=16); Qdrant will now build the index in the background")
    elif cfg.defer_index:
        log.warning("Run did not finish; HNSW stays disabled. Re-run to completion (or re-enable it manually).")
    return stored


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = config_from_args(args)
    setup_logging(cfg.log_file)
    log.info("=" * 78)
    log.info(
        "Run started | qdrant: %s (collection=%s) | input: %s | state: %s | log: %s",
        cfg.qdrant_url, cfg.collection, cfg.input_path, cfg.state_file, cfg.log_file,
    )
    t_start = time.time()
    try:
        client = make_client(cfg)
        run(cfg, client)
        log.info("Run finished in %s", human_time(time.time() - t_start))
        return 0
    except KeyboardInterrupt:
        log.warning("Interrupted after %s | state holds only confirmed progress; re-run to resume",
                    human_time(time.time() - t_start))
        return 130
    except SystemExit:
        raise
    except Exception:
        log.exception("Run failed after %s", human_time(time.time() - t_start))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
