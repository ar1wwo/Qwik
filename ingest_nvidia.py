import json
import logging
import multiprocessing as mp
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")

from fastembed import TextEmbedding  # noqa: E402
from qdrant_client import QdrantClient, models  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "wikipedia"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
INPUT_PATH = str(BASE_DIR / "sanitized")
LOG_FILE = BASE_DIR / "ingest.log"
STATE_FILE = BASE_DIR / "ingest_state.json"
RESET_STATE = False  # set True once if starting a brand-new run from index 0

TOTAL_CPU_THREADS = os.cpu_count() or 2
HALF_THREADS = max(1, TOTAL_CPU_THREADS // 2)

# Set to None to auto-detect all GPUs via nvidia-smi, or e.g. [0, 1]
GPU_DEVICE_IDS: list[int] | None = None
ENABLE_CPU_ASSIST = True  # only uses CPU when GPUs are busy and queue has backlog
CPU_ASSIST_WORKERS = max(1, HALF_THREADS // 2)
CPU_ORT_THREADS = HALF_THREADS

UUID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # DNS namespace

UPSERT_BATCH = 512  # chunks per Qdrant upsert
GPU_EMBED_BATCH = 256  # chunks per GPU batch
CPU_EMBED_BATCH = 64  # chunks per CPU fallback batch
UPLOAD_WORKERS = HALF_THREADS  # concurrent Qdrant upserts (half of CPU threads)
QUEUE_DEPTH = 16  # parsed batches waiting for embedders

log = logging.getLogger("ingest")
state_lock = threading.Lock()

# Worker-local state inside spawned per-GPU processes
_WORKER_GPU_ID: int | None = None
_WORKER_MODEL: TextEmbedding | None = None


def prompt_value(label: str, default: str, env_var: str | None = None) -> str:
    if env_var and os.environ.get(env_var):
        return os.environ[env_var].strip().strip('"').strip("'")
    if not sys.stdin.isatty():
        return default
    try:
        raw = input(f"{label} [{default}]: ").strip().strip('"').strip("'")
    except EOFError:
        return default
    return raw or default


def prompt_runtime_config(
    default_url: str,
    default_collection: str,
    default_input_path: str,
) -> tuple[str, str, str]:
    parsed_host = "127.0.0.1"
    parsed_port = "6333"
    without_scheme = default_url.split("://", 1)[-1].split("/", 1)[0]
    if ":" in without_scheme:
        parsed_host, parsed_port = without_scheme.rsplit(":", 1)
    elif without_scheme:
        parsed_host = without_scheme

    print("\n--- Ingestion Target Configuration ---")
    qdrant_ip = prompt_value("Qdrant IP / host", parsed_host, "QDRANT_IP")
    qdrant_port = prompt_value("Qdrant port", parsed_port, "QDRANT_PORT")
    collection_name = prompt_value("Qdrant collection name", default_collection, "COLLECTION_NAME")
    input_path = prompt_value("Input text directory", default_input_path)

    host_formatted = (
        f"[{qdrant_ip}]" if ":" in qdrant_ip and not qdrant_ip.startswith("[") else qdrant_ip
    )
    qdrant_url = f"http://{host_formatted}:{qdrant_port}"
    return qdrant_url, collection_name, input_path


def detect_gpu_ids() -> list[int]:
    if GPU_DEVICE_IDS is not None:
        return list(GPU_DEVICE_IDS)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        ids = [int(line.strip()) for line in out.splitlines() if line.strip().isdigit()]
        if ids:
            return ids
    except Exception:
        pass
    return [0]


def _init_gpu_worker(model_name: str):
    """Initialize a single GPU inside a spawned worker process."""
    global _WORKER_GPU_ID, _WORKER_MODEL
    idx = mp.current_process()._identity[0] - 1  # 0-based worker index
    gpu_ids = detect_gpu_ids()
    gpu_id = gpu_ids[idx % len(gpu_ids)]
    _WORKER_GPU_ID = gpu_id

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")

    from fastembed import TextEmbedding as _TE

    _WORKER_MODEL = _TE(
        model_name=model_name,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


def _embed_on_gpu_worker(texts: list[str], batch_size: int) -> tuple[int, list[list[float]]]:
    assert _WORKER_MODEL is not None and _WORKER_GPU_ID is not None
    vectors = [vec.tolist() for vec in _WORKER_MODEL.embed(texts, batch_size=batch_size)]
    return _WORKER_GPU_ID, vectors


# ---------------------------------------------------------------------------
# Logging, state persistence, and formatting helpers
# ---------------------------------------------------------------------------


def setup_logging():
    """Console shows INFO and up; the log file also keeps DEBUG (per-upsert timings)."""
    log.setLevel(logging.DEBUG)
    log.propagate = False
    log.handlers.clear()

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    log.addHandler(console)

    try:
        fh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    except OSError as exc:
        log.warning("Could not open log file %s (%s) - logging to console only", LOG_FILE, exc)
        return
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s"))
    log.addHandler(fh)


def load_state() -> dict:
    if RESET_STATE or not STATE_FILE.exists():
        return {"file_idx": 0, "next_chunk_in_file": 0, "total_ingested": 0}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return {
            "file_idx": int(data.get("file_idx", 0)),
            "next_chunk_in_file": int(data.get("next_chunk_in_file", 0)),
            "total_ingested": int(data.get("total_ingested", 0)),
        }
    except Exception as exc:
        log.warning("Could not read state file %s (%r) - starting from 0", STATE_FILE, exc)
        return {"file_idx": 0, "next_chunk_in_file": 0, "total_ingested": 0}


def save_state(state: dict):
    with state_lock:
        payload = {
            "file_idx": state["file_idx"],
            "next_chunk_in_file": state["next_chunk_in_file"],
            "total_ingested": state["total_ingested"],
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        tmp_file = STATE_FILE.with_suffix(".tmp")
        tmp_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_file, STATE_FILE)


def make_point_id(rel_file: str, doc_id: str, section: str, chunk_idx_in_file: int) -> str:
    key = f"{rel_file}|{doc_id}|{section}|{chunk_idx_in_file}"
    return str(uuid.uuid5(UUID_NAMESPACE, key))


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


def describe_sources(sources, root: Path) -> str:
    first = rel_path(sources[0], root)
    if len(sources) == 1:
        return first
    return f"{first} -> {rel_path(sources[-1], root)} ({len(sources)} files)"


def ensure_collection(client: QdrantClient, collection_name: str):
    if client.collection_exists(collection_name):
        log.info("Collection '%s' already exists", collection_name)
        return
    log.info("Collection '%s' not found - creating it", collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.COSINE,
        ),
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                always_ram=True,
            )
        ),
    )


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


def clean_text(s: str) -> str:
    s = re.sub(r"\[\[update\]\]", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\(\s*[,;]?\s*\)", "", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def is_heading(line: str) -> bool:
    line = line.strip()
    if not line or not line.endswith(".") or line.endswith(".."):
        return False
    if len(line) > 90:
        return False
    words = line[:-1].split()
    if not (1 <= len(words) <= 10):
        return False
    prose_markers = {
        " is ", " are ", " was ", " were ", " has ", " have ", " had ",
        " in ", " of ", " to ", " for ", " with ",
    }
    padded = f" {line[:-1].lower()} "
    if any(m in padded for m in prose_markers) and len(words) > 5:
        return False
    return True


def parse_sections(title: str, raw_body: str):
    lines = [ln.strip() for ln in raw_body.splitlines() if ln.strip()]
    if not lines:
        return []

    idx = 0
    if lines[idx].lower() == title.lower():
        idx += 1

    subtitle = ""
    if idx < len(lines) and not is_heading(lines[idx]) and len(lines[idx]) < 120:
        if len(lines[idx].split()) <= 12 and not lines[idx].endswith("."):
            subtitle = lines[idx]
            idx += 1

    sections = []
    current_section = "Summary"
    current_paras = []

    def flush():
        if not current_paras:
            return
        if current_section.lower() in SKIP_SECTIONS:
            return
        joined = clean_text("\n".join(current_paras))
        if len(joined) >= 60:
            sections.append((current_section, joined))

    while idx < len(lines):
        line = lines[idx]
        if is_heading(line):
            flush()
            current_paras = []
            current_section = line[:-1].strip()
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
                chunks.append({
                    "doc_id": doc_id,
                    "url": url,
                    "title": title,
                    "section": section_name,
                    "text": header + piece,
                })
            if end >= len(body):
                break
            start = max(end - overlap, start + 1)

    return chunks


# ---------------------------------------------------------------------------
# Resumable Pipeline
# ---------------------------------------------------------------------------


def iter_chunks(files, root: Path, folder_counts: Counter, stats: dict, start_state: dict):
    """Yield (file_idx, next_file_idx, next_chunk_in_file, source_file, chunk) from resume point."""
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
            doc_chunks_emitted = 0
            if parsed:
                title, subtitle, sections = parsed
                for chunk in make_chunks(m.group("id"), m.group("url"), title, subtitle, sections):
                    current_pos = chunk_pos
                    chunk_pos += 1
                    if current_pos < skip_chunks:
                        continue
                    chunk["id"] = make_point_id(rel_file, chunk["doc_id"], chunk["section"], current_pos)
                    doc_chunks_emitted += 1
                    yielded_in_file += 1
                    yield (file_idx, file_idx, chunk_pos, f, chunk)
            if doc_chunks_emitted == 0:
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


def iter_batches(files, root, folder_counts, stats, start_state):
    """Group chunks into upsert-sized batches, tracking exact resume cursor."""
    batch, sources = [], []
    last_cursor = (start_state["file_idx"], start_state["next_chunk_in_file"])

    for file_idx, next_f_idx, next_c_idx, f, chunk in iter_chunks(
        files, root, folder_counts, stats, start_state
    ):
        if chunk is not None:
            batch.append(chunk)
            if not sources or sources[-1] != f:
                sources.append(f)
            last_cursor = (file_idx, next_c_idx)
            if len(batch) == UPSERT_BATCH:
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


def producer(files, root, folder_counts, stats, start_state, q: queue.Queue):
    try:
        seq = 0
        for batch, sources, cursor in iter_batches(files, root, folder_counts, stats, start_state):
            q.put((seq, batch, sources, cursor))
            seq += 1
    except BaseException as exc:
        log.error("[parse] failed while parsing %s: %r", stats.get("current"), exc)
        q.put(exc)
    else:
        q.put(None)


def upsert_batch(client: QdrantClient, collection_name: str, points, batch_no: int):
    t0 = time.time()
    client.upsert(collection_name=collection_name, points=points, wait=True)
    log.debug("[upsert] batch %d: %d points stored in %.2fs", batch_no, len(points), time.time() - t0)


def build_cpu_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=MODEL_NAME, threads=CPU_ORT_THREADS)


def ingest_path(
    target: str,
    client: QdrantClient,
    collection_name: str,
    gpu_ids: list[int],
    cpu_model: TextEmbedding | None,
    state: dict,
):
    target_path = Path(target)
    if target_path.is_file():
        root, files = target_path.parent, [target_path]
    else:
        root, files = target_path, sorted(
            (f for f in target_path.rglob("*") if f.is_file()),
            key=lambda p: p.relative_to(target_path).as_posix(),
        )
    if not files:
        log.warning("No files found under %s", target_path)
        return 0

    if state["file_idx"] >= len(files):
        log.info("All %d file(s) already completed according to %s", len(files), STATE_FILE)
        return 0

    folder_counts = Counter(f.parent for f in files)
    total_bytes = sum(f.stat().st_size for f in files)
    log.info(
        "Found %d file(s) in %d folder(s) (%s) under %s | resuming at file %d/%d, chunk %d",
        len(files),
        len(folder_counts),
        human_size(total_bytes),
        target_path,
        state["file_idx"] + 1,
        len(files),
        state["next_chunk_in_file"],
    )

    stats = {"files": 0, "docs": 0, "empty_docs": 0, "current": None}
    q: queue.Queue = queue.Queue(maxsize=QUEUE_DEPTH)
    threading.Thread(
        target=producer,
        args=(files, root, folder_counts, stats, dict(state), q),
        name="parser",
        daemon=True,
    ).start()

    session_ingested = 0
    batch_counter = 0
    next_expected_seq = 0
    completed_batches: dict[int, tuple[int, int, int]] = {}
    inflight_upserts: deque = deque()
    t0 = time.time()

    def commit_contiguous_state():
        nonlocal next_expected_seq
        advanced = False
        while next_expected_seq in completed_batches:
            next_f, next_c, pts_count = completed_batches.pop(next_expected_seq)
            state["file_idx"] = next_f
            state["next_chunk_in_file"] = next_c
            state["total_ingested"] += pts_count
            next_expected_seq += 1
            advanced = True
        if advanced:
            save_state(state)

    def finalize_embedded_batch(
        device_label: str,
        seq: int,
        batch: list[dict],
        sources: list[Path],
        next_f_idx: int,
        next_c_idx: int,
        vectors: list[list[float]],
        embed_s: float,
    ):
        nonlocal batch_counter, session_ingested
        points = [
            models.PointStruct(
                id=chunk["id"],
                vector=vec,
                payload={k: v for k, v in chunk.items() if k != "id"},
            )
            for chunk, vec in zip(batch, vectors)
        ]

        with state_lock:
            batch_counter += 1
            b_no = batch_counter
            session_ingested += len(points)
            cur_session = session_ingested
            cur_total = state["total_ingested"] + len(points)
            rate = cur_session / max(time.time() - t0, 1e-9)

        log.info(
            "[embed:%s] batch %d (seq %d) | %d chunks | session %s (~%s total) | "
            "%.0f chunks/s | embed %.2fs | queue %d/%d | from %s",
            device_label,
            b_no,
            seq,
            len(points),
            f"{cur_session:,}",
            f"{cur_total:,}",
            rate,
            embed_s,
            q.qsize(),
            QUEUE_DEPTH,
            describe_sources(sources, root),
        )
        return seq, next_f_idx, next_c_idx, len(points), (b_no, points)

    def run_cpu_assist_batch(work_item):
        assert cpu_model is not None
        seq, batch, sources, (next_f_idx, next_c_idx) = work_item
        if not batch:
            return seq, next_f_idx, next_c_idx, 0, None

        t_embed = time.time()
        vectors = [
            vec.tolist()
            for vec in cpu_model.embed([c["text"] for c in batch], batch_size=CPU_EMBED_BATCH)
        ]
        embed_s = time.time() - t_embed

        return finalize_embedded_batch(
            "cpu-assist", seq, batch, sources, next_f_idx, next_c_idx, vectors, embed_s
        )

    spawn_ctx = mp.get_context("spawn")
    num_gpu_workers = len(gpu_ids)
    max_gpu_inflight = max(num_gpu_workers, num_gpu_workers * 2)
    max_cpu_inflight = CPU_ASSIST_WORKERS if cpu_model is not None else 0

    try:
        with (
            ProcessPoolExecutor(
                max_workers=num_gpu_workers,
                mp_context=spawn_ctx,
                initializer=_init_gpu_worker,
                initargs=(MODEL_NAME,),
            ) as gpu_pool,
            ThreadPoolExecutor(
                max_workers=max(1, max_cpu_inflight), thread_name_prefix="cpu_embed"
            ) as cpu_pool,
            ThreadPoolExecutor(max_workers=UPLOAD_WORKERS, thread_name_prefix="upsert") as upsert_pool,
        ):
            inflight_embeds: dict = {}
            producer_done = False

            while not producer_done or inflight_embeds:
                gpu_active = sum(1 for kind, _, _ in inflight_embeds.values() if kind == "gpu")
                cpu_active = sum(1 for kind, _, _ in inflight_embeds.values() if kind == "cpu")

                while gpu_active < max_gpu_inflight and not producer_done:
                    try:
                        item = q.get(timeout=0.02)
                    except queue.Empty:
                        break
                    if item is None:
                        producer_done = True
                        break
                    if isinstance(item, BaseException):
                        raise item

                    seq, batch, sources, (next_f_idx, next_c_idx) = item
                    if not batch:
                        completed_batches[seq] = (next_f_idx, next_c_idx, 0)
                        commit_contiguous_state()
                        continue

                    texts = [c["text"] for c in batch]
                    fut = gpu_pool.submit(_embed_on_gpu_worker, texts, GPU_EMBED_BATCH)
                    inflight_embeds[fut] = ("gpu", item, time.time())
                    gpu_active += 1

                while (
                    cpu_model is not None
                    and cpu_active < max_cpu_inflight
                    and gpu_active >= max_gpu_inflight
                    and q.qsize() >= 2
                    and not producer_done
                ):
                    try:
                        item = q.get_nowait()
                    except queue.Empty:
                        break
                    if item is None:
                        producer_done = True
                        break
                    if isinstance(item, BaseException):
                        raise item

                    seq, batch, sources, (next_f_idx, next_c_idx) = item
                    if not batch:
                        completed_batches[seq] = (next_f_idx, next_c_idx, 0)
                        commit_contiguous_state()
                        continue

                    fut = cpu_pool.submit(run_cpu_assist_batch, item)
                    inflight_embeds[fut] = ("cpu", item, time.time())
                    cpu_active += 1

                if not inflight_embeds:
                    continue

                try:
                    for fut in as_completed(list(inflight_embeds.keys()), timeout=0.2):
                        kind, item, t_sub = inflight_embeds.pop(fut)
                        seq, batch, sources, (next_f_idx, next_c_idx) = item
                        if kind == "gpu":
                            used_gpu_id, vectors = fut.result()
                            result_tuple = finalize_embedded_batch(
                                f"gpu:{used_gpu_id}",
                                seq,
                                batch,
                                sources,
                                next_f_idx,
                                next_c_idx,
                                vectors,
                                time.time() - t_sub,
                            )
                        else:
                            result_tuple = fut.result()

                        _, next_f, next_c, pts_len, upsert_payload = result_tuple
                        if upsert_payload is not None:
                            b_no, pts = upsert_payload
                            inflight_upserts.append(
                                upsert_pool.submit(upsert_batch, client, collection_name, pts, b_no)
                            )
                            while len(inflight_upserts) > UPLOAD_WORKERS:
                                inflight_upserts.popleft().result()
                        completed_batches[seq] = (next_f, next_c, pts_len)
                        commit_contiguous_state()
                        break
                except TimeoutError:
                    pass

            while inflight_upserts:
                inflight_upserts.popleft().result()
            commit_contiguous_state()
    finally:
        save_state(state)

    elapsed = time.time() - t0
    log.info(
        "[done] %s chunks stored this run (%s state total) | %d file(s), %s docs (%s yielded no chunks) | %s | avg %.0f chunks/s",
        f"{session_ingested:,}",
        f"{state['total_ingested']:,}",
        stats["files"],
        f"{stats['docs']:,}",
        f"{stats['empty_docs']:,}",
        human_time(elapsed),
        session_ingested / max(elapsed, 1e-9),
    )
    return session_ingested


def main():
    qdrant_url, collection_name, input_path = prompt_runtime_config(
        QDRANT_URL, COLLECTION_NAME, INPUT_PATH
    )
    setup_logging()
    state = load_state()
    gpu_ids = detect_gpu_ids()
    log.info("=" * 78)
    log.info(
        "Run started | qdrant: %s (collection=%s) | input: %s | state: %s (file_idx=%d, next_chunk=%d) | log: %s",
        qdrant_url,
        collection_name,
        input_path,
        STATE_FILE,
        state["file_idx"],
        state["next_chunk_in_file"],
        LOG_FILE,
    )
    log.info(
        "Config: total_cpu_threads=%d, half_threads=%d, gpus=%s, cpu_assist=%s "
        "(workers=%d, ort_threads=%d), gpu_batch=%d, upsert_batch=%d, upload_workers=%d",
        TOTAL_CPU_THREADS,
        HALF_THREADS,
        gpu_ids,
        ENABLE_CPU_ASSIST,
        CPU_ASSIST_WORKERS if ENABLE_CPU_ASSIST else 0,
        CPU_ORT_THREADS,
        GPU_EMBED_BATCH,
        UPSERT_BATCH,
        UPLOAD_WORKERS,
    )
    t_start = time.time()
    try:
        client = QdrantClient(url=qdrant_url, timeout=120)
        log.info("Connecting to Qdrant at %s", qdrant_url)
        ensure_collection(client, collection_name)
        try:
            existing = client.get_collection(collection_name).points_count
            if existing is not None:
                log.info("Collection '%s' currently holds %s points", collection_name, f"{existing:,}")
        except Exception as exc:
            log.warning("Could not read collection size: %r", exc)

        log.info(
            "Spawning %d GPU worker process(es) for model %s on GPUs %s ...",
            len(gpu_ids),
            MODEL_NAME,
            gpu_ids,
        )
        t_model = time.time()
        cpu_model = build_cpu_embedder() if ENABLE_CPU_ASSIST else None
        log.info("CPU assist ready in %.1fs (GPU workers init on pool start)", time.time() - t_model)

        ingest_path(input_path, client, collection_name, gpu_ids, cpu_model, state)
        log.info("Run finished in %s", human_time(time.time() - t_start))
    except KeyboardInterrupt:
        save_state(state)
        log.warning(
            "Interrupted by user after %s | saved state at file_idx=%d, next_chunk=%d",
            human_time(time.time() - t_start),
            state["file_idx"],
            state["next_chunk_in_file"],
        )
        raise SystemExit(130)
    except Exception:
        save_state(state)
        log.exception("Run failed after %s", human_time(time.time() - t_start))
        raise


if __name__ == "__main__":
    main()
