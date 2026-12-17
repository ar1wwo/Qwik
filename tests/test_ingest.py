import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ingest  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

BODY = (
    "{t} is a place used by this test suite. It exists only to produce enough text so the chunker "
    "has to split it into several overlapping pieces, one after another, across the section. " * 6
)


def make_corpus(root: Path, n_files: int = 4, docs_per_file: int = 5) -> Path:
    for fi in range(n_files):
        sub = root / f"A{fi % 2}"
        sub.mkdir(parents=True, exist_ok=True)
        parts = []
        for di in range(docs_per_file):
            title = f"Town {fi}-{di}"
            parts.append(
                f'<doc id="{fi}{di}" url="https://example.org/?curid={fi}{di}" title="{title}">\n'
                f"{title}\n"
                f"{BODY.format(t=title)}\n"
                f"History.\n"
                f"{BODY.format(t=title + ' history')}\n"
                f"References.\n"
                f"Reference text that must never be ingested because the section is skipped entirely.\n"
                f"</doc>\n"
            )
        (sub / f"wiki_{fi:02d}").write_text("".join(parts), encoding="utf-8")
    return root


def make_cfg(tmp_path: Path, **kw) -> ingest.Config:
    base = dict(
        device="cpu",
        collection="t",
        input_path=str(tmp_path / "sanitized"),
        state_file=tmp_path / "state.json",
        log_file=tmp_path / "ingest.log",
        fake_embeddings=True,
        chunk_chars=300,
        chunk_overlap=50,
        upsert_batch=8,
        embed_batch=4,
        upload_workers=2,
        queue_depth=4,
        qdrant_url=":memory:",
    )
    base.update(kw)
    return ingest.Config(**base)


def expected_ids(cfg: ingest.Config) -> set[str]:
    root, files = ingest.list_input_files(Path(cfg.input_path))
    stats = {"files": 0, "docs": 0, "empty_docs": 0, "current": None}
    ids = set()
    for *_, chunk in ingest.iter_chunks(
        files, root, Counter(f.parent for f in files), stats,
        ingest.blank_state(), cfg.chunk_chars, cfg.chunk_overlap,
    ):
        if chunk is not None:
            ids.add(chunk["id"])
    return ids


def stored_ids(client: QdrantClient, collection: str) -> set[str]:
    ids, offset = set(), None
    while True:
        points, offset = client.scroll(collection, limit=500, offset=offset, with_payload=False)
        ids.update(str(p.id) for p in points)
        if offset is None:
            return ids


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(ingest, "RETRY_BASE_SLEEP", 0.0)
    monkeypatch.setattr(ingest, "UPSERT_RETRIES", 2)


@pytest.fixture
def corpus(tmp_path):
    make_corpus(tmp_path / "sanitized")
    return tmp_path


class FlakyClient:
    """Delegates to a real client but makes upsert fail permanently after N successful calls."""

    def __init__(self, inner, fail_after: int):
        self._inner, self._left = inner, fail_after

    def upsert(self, *a, **kw):
        if self._left <= 0:
            raise ConnectionError("simulated Qdrant outage")
        self._left -= 1
        return self._inner.upsert(*a, **kw)

    def __getattr__(self, name):
        return getattr(self._inner, name)


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line,expected",
    [
        ("History.", True),
        ("Early life and education.", True),
        ("See also.", True),
        ("Awards and nominations.", True),
        ("He died in 1990.", False),
        ("Smith won the championship that year.", False),
        ("It rained.", False),
        ("The film was released in 2004.", False),
        ("Paris is the capital of France.", False),
        ("Smith claimed the title.", False),
        ("not capitalised.", False),
    ],
)
def test_is_heading(line, expected):
    assert ingest.is_heading(line) is expected


def test_short_sentence_is_not_a_section():
    body = (
        "Example Town\n"
        "Example Town is a town in Belgium with a long history stretching back many centuries and a market.\n"
        "History.\n"
        "The town was founded in 1100 by settlers from the east and grew steadily over the centuries.\n"
        "He died in 1990.\n"
        "His son took over the family business and expanded it across the region, opening several shops.\n"
    )
    _, _, sections = ingest.parse_sections("Example Town", body)
    assert [name for name, _ in sections] == ["Summary", "History"]
    assert "He died in 1990." in sections[1][1]


def test_section_markers_win_over_heuristic():
    body = (
        "Section::::Early life.\n"
        "He was born in a small village and moved to the city with his family when he was twelve years old.\n"
        "Short line here.\n"
        "Section::::Career.\n"
        "He worked as a clerk for many years before finally founding the company that carries his name today.\n"
    )
    _, _, sections = ingest.parse_sections("X", body)
    assert [n for n, _ in sections] == ["Early life", "Career"]
    assert "Short line here." in sections[0][1]


def test_parse_sections_empty_returns_none():
    assert ingest.parse_sections("X", "   \n  ") is None


def test_chunking_and_ids_are_deterministic(corpus):
    cfg = make_cfg(corpus)
    a, b = expected_ids(cfg), expected_ids(cfg)
    assert a == b and len(a) > 20


# ---------------------------------------------------------------------------
# ordered commit
# ---------------------------------------------------------------------------


def test_committer_only_advances_contiguously(tmp_path):
    state = ingest.blank_state()
    c = ingest.Committer(state, tmp_path / "s.json")
    c.complete(1, (0, 20), 10)
    assert (state["file_idx"], state["next_chunk_in_file"], state["total_ingested"]) == (0, 0, 0)
    c.complete(2, (1, 0), 5)
    assert state["total_ingested"] == 0  # seq 0 still outstanding
    c.complete(0, (0, 10), 10)
    assert (state["file_idx"], state["next_chunk_in_file"], state["total_ingested"]) == (1, 0, 25)
    assert json.loads((tmp_path / "s.json").read_text())["total_ingested"] == 25
    c.assert_complete(3)


def test_committer_detects_gaps(tmp_path):
    c = ingest.Committer(ingest.blank_state(), tmp_path / "s.json")
    c.complete(1, (0, 5), 5)
    with pytest.raises(RuntimeError):
        c.assert_complete(2)


# ---------------------------------------------------------------------------
# end-to-end (fake embeddings, in-memory Qdrant)
# ---------------------------------------------------------------------------


def test_cpu_pipeline_ingests_everything_and_is_idempotent(corpus):
    cfg = make_cfg(corpus)
    client = QdrantClient(":memory:")
    stored = ingest.run(cfg, client)
    want = expected_ids(cfg)
    assert stored == len(want)
    assert stored_ids(client, "t") == want

    # skipped section never ingested
    pts, _ = client.scroll("t", limit=1000, with_payload=True)
    assert all(p.payload["section"] != "References" for p in pts)

    # second run: nothing to do
    assert ingest.run(cfg, client) == 0

    # --reset re-sends everything but overwrites the same IDs (no duplicates)
    cfg.reset = True
    ingest.run(cfg, client)
    assert stored_ids(client, "t") == want


def test_failed_upsert_does_not_advance_state_and_resume_loses_nothing(corpus):
    cfg = make_cfg(corpus)
    inner = QdrantClient(":memory:")
    want = expected_ids(cfg)

    flaky = FlakyClient(inner, fail_after=3)
    with pytest.raises(RuntimeError):
        ingest.run(cfg, flaky)

    state = json.loads(cfg.state_file.read_text())
    got = stored_ids(inner, "t")
    assert 0 < len(got) < len(want)
    # progress on disk never exceeds what Qdrant actually confirmed
    assert state["total_ingested"] <= len(got)

    # outage over: resume must end with every chunk present
    ingest.run(cfg, inner)
    assert stored_ids(inner, "t") == want


def test_gpu_path_with_two_fake_workers(corpus):
    cfg = make_cfg(corpus, device="gpu", gpus="0,1", cpu_assist=True, upload_workers=2)
    client = QdrantClient(":memory:")
    ingest.run(cfg, client)
    assert stored_ids(client, "t") == expected_ids(cfg)


def test_gpu_path_failure_then_resume(corpus):
    cfg = make_cfg(corpus, device="gpu", gpus="0,1", cpu_assist=False)
    inner = QdrantClient(":memory:")
    with pytest.raises(RuntimeError):
        ingest.run(cfg, FlakyClient(inner, fail_after=2))
    state = json.loads(cfg.state_file.read_text())
    assert state["total_ingested"] <= len(stored_ids(inner, "t"))
    ingest.run(cfg, inner)
    assert stored_ids(inner, "t") == expected_ids(cfg)


# ---------------------------------------------------------------------------
# safety checks
# ---------------------------------------------------------------------------


def test_refuses_resume_when_settings_changed(corpus):
    cfg = make_cfg(corpus)
    client = QdrantClient(":memory:")
    ingest.run(cfg, client)  # completes; fingerprint saved
    state = json.loads(cfg.state_file.read_text())
    state.update(file_idx=1, next_chunk_in_file=3)  # pretend it was interrupted
    cfg.state_file.write_text(json.dumps(state))

    cfg2 = make_cfg(corpus, chunk_chars=500)
    with pytest.raises(SystemExit, match="fingerprint mismatch"):
        ingest.run(cfg2, client)


def test_refuses_old_state_without_fingerprint(corpus):
    cfg = make_cfg(corpus)
    cfg.state_file.write_text(json.dumps({"file_idx": 2, "next_chunk_in_file": 10, "total_ingested": 99}))
    with pytest.raises(SystemExit, match="no fingerprint"):
        ingest.run(cfg, QdrantClient(":memory:"))


def test_refuses_resume_into_missing_collection(corpus):
    cfg = make_cfg(corpus)
    client = QdrantClient(":memory:")
    ingest.run(cfg, client)
    state = json.loads(cfg.state_file.read_text())
    state.update(file_idx=1, next_chunk_in_file=3)
    cfg.state_file.write_text(json.dumps(state))
    with pytest.raises(SystemExit, match="did not exist"):
        ingest.run(cfg, QdrantClient(":memory:"))  # brand-new empty Qdrant


def test_input_path_env_is_honoured(monkeypatch, tmp_path):
    monkeypatch.setenv("INPUT_PATH", str(tmp_path / "elsewhere"))
    cfg = ingest.config_from_args(ingest.parse_args(["-y"]), interactive=False)
    assert cfg.input_path == str(tmp_path / "elsewhere")


def test_dimension_mismatch_is_caught(corpus):
    from qdrant_client import models

    client = QdrantClient(":memory:")
    client.create_collection("t", vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE))
    with pytest.raises(SystemExit, match="vector size 768"):
        ingest.run(make_cfg(corpus), client)
