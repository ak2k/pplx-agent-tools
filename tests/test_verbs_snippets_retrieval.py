"""In-process retrieval tests for verbs/snippets.py.

Exercises `_build_index` + `_hybrid_retrieve` with synthetic vectors (no
fastembed model required), so the SQL + RRF math is verified without paying
the ONNX-cold-start cost in CI.

The pure-helper coverage (split, escape, blob roundtrip) lives in
`test_verbs_snippets.py`; this file targets the retrieval pipeline.
"""

from __future__ import annotations

import sqlite3

import pytest

from pplx_agent_tools.errors import SchemaError
from pplx_agent_tools.verbs.snippets import (
    RRF_K,
    _build_index,
    _fts5_escape,
    _hybrid_retrieve,
    _vec_to_blob,
)

URL_A = "https://a.example/page"
URL_B = "https://b.example/page"


def _make_rows() -> tuple[list[tuple[str, str, int]], list[list[float]]]:
    """Return canned (rows, vectors) for a small 2-URL corpus.

    Vectors are 3-dim and crafted so that a query vector `[1.0, 0.0, 0.0]`
    is closest to "claude code is a CLI" (cosine ~1) and farthest from
    "completely unrelated banana bread recipe" (cosine 0).
    """
    rows = [
        (URL_A, "claude code is a CLI for talking to claude", 9),
        (URL_A, "the CLI supports plugins and skills", 6),
        (URL_A, "completely unrelated banana bread recipe", 5),
        (URL_B, "another page about claude code architecture", 6),
        (URL_B, "this paragraph has no relevant terms whatsoever", 7),
    ]
    vecs = [
        [1.0, 0.0, 0.0],  # most similar to query
        [0.9, 0.1, 0.0],  # second most
        [0.0, 0.0, 1.0],  # orthogonal
        [0.8, 0.2, 0.0],  # similar (other URL)
        [0.0, 1.0, 0.0],  # orthogonal
    ]
    return rows, vecs


@pytest.fixture
def conn() -> sqlite3.Connection:
    """Build the in-memory index once per test."""
    rows, vecs = _make_rows()
    return _build_index(rows, vecs, dim=3)


def test_retrieve_scopes_results_to_requested_url(conn: sqlite3.Connection) -> None:
    """A query for URL_A must never return paragraphs from URL_B."""
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    results = _hybrid_retrieve(conn, _fts5_escape("claude code CLI"), query_blob, URL_A, k=5)
    assert results, "expected at least one hit for URL_A"
    # Every result text must be one of URL_A's rows
    rows, _ = _make_rows()
    url_a_texts = {text for url, text, _ in rows if url == URL_A}
    for text, _, _ in results:
        assert text in url_a_texts


def test_retrieve_orders_by_rrf_score_descending(conn: sqlite3.Connection) -> None:
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    results = _hybrid_retrieve(conn, _fts5_escape("claude code CLI"), query_blob, URL_A, k=5)
    scores = [score for _, score, _ in results]
    assert scores == sorted(scores, reverse=True), "RRF scores must be descending"


def test_retrieve_top_hit_is_most_relevant(conn: sqlite3.Connection) -> None:
    """BM25 (matches "claude code") + cosine (vec=[1,0,0]) both rank the
    first row highest, so it must come out on top under RRF."""
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    results = _hybrid_retrieve(conn, _fts5_escape("claude code CLI"), query_blob, URL_A, k=5)
    top_text, _, _ = results[0]
    assert top_text == "claude code is a CLI for talking to claude"


def test_retrieve_returns_word_count_for_token_budgeting(conn: sqlite3.Connection) -> None:
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    results = _hybrid_retrieve(conn, _fts5_escape("CLI"), query_blob, URL_A, k=5)
    rows, _ = _make_rows()
    expected = {text: words for url, text, words in rows if url == URL_A}
    for text, _, words in results:
        assert words == expected[text]


def test_rrf_score_in_expected_range_when_both_indices_hit_top(conn: sqlite3.Connection) -> None:
    """The first row is rank-1 in both BM25 and vector indices, so its RRF
    score must be exactly 2/(RRF_K + 1).
    """
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    results = _hybrid_retrieve(conn, _fts5_escape("claude code"), query_blob, URL_A, k=5)
    top_text, top_score, _ = results[0]
    assert top_text == "claude code is a CLI for talking to claude"
    expected = 2.0 / (RRF_K + 1)
    # Float comparison: RRF math is exact rationals, but float32 in the
    # vec roundtrip may introduce rounding. A 1e-9 epsilon is well outside
    # anything that could shift ranks.
    assert abs(top_score - expected) < 1e-9


def test_retrieve_handles_query_with_no_bm25_match(conn: sqlite3.Connection) -> None:
    """If the FTS5 side returns zero rows, the vector side must still rank
    paragraphs (covering paraphrased / non-keyword queries).
    """
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    results = _hybrid_retrieve(conn, _fts5_escape("xyzzy-not-a-word"), query_blob, URL_A, k=5)
    # vector index should still return URL_A's rows
    assert results, "vector index must contribute when BM25 misses"
    rows, _ = _make_rows()
    url_a_texts = {text for url, text, _ in rows if url == URL_A}
    for text, _, _ in results:
        assert text in url_a_texts
    # Vector-only ranking must still place the closest vector first
    # (query=[1,0,0], row 0 vec=[1,0,0] is exact match). Catches a sign or
    # ORDER BY distance direction flip in _hybrid_retrieve's vector branch.
    assert results[0][0] == "claude code is a CLI for talking to claude"


def test_retrieve_handles_url_with_no_paragraphs() -> None:
    """A URL that exists in the request but never made it into the index
    must yield an empty result, not crash.
    """
    rows, vecs = _make_rows()
    conn = _build_index(rows, vecs, dim=3)
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    results = _hybrid_retrieve(
        conn, _fts5_escape("claude"), query_blob, "https://never-indexed/", k=5
    )
    assert results == []


def test_retrieve_k_limits_per_index_candidates() -> None:
    """k=1 should restrict each index to one candidate, so RRF merges at
    most 2 distinct rows (BM25-top union vector-top).
    """
    rows, vecs = _make_rows()
    conn = _build_index(rows, vecs, dim=3)
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    results = _hybrid_retrieve(conn, _fts5_escape("claude code CLI"), query_blob, URL_A, k=1)
    assert 1 <= len(results) <= 2


def test_retrieve_sparse_url_still_gets_vector_signal() -> None:
    """Regression: sqlite-vec's MATCH is a GLOBAL top-K. A sparse URL whose
    single row is farther from the query than every dense-URL row would be
    excluded by a global top-k, so retrieval must pre-filter to the URL.
    """
    # Dense URL: 9 rows near (1,0,0) — strictly closer to the query.
    # Sparse URL: 1 row at (0.2,0.9,0) — farther, so a global top-k drops it.
    rows = [("https://dense/", f"dense paragraph {i}", 3) for i in range(9)]
    rows.append(("https://sparse/", "the one matching paragraph", 4))
    vecs: list[list[float]] = [[1.0, 0.0, 0.0] for _ in range(9)]
    vecs.append([0.2, 0.9, 0.0])

    conn = _build_index(rows, vecs, dim=3)
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    # Use a query term that doesn't match the sparse row, so BM25 contributes
    # nothing — vector retrieval is the only path to surface this paragraph.
    results = _hybrid_retrieve(conn, _fts5_escape("xyzzy"), query_blob, "https://sparse/", k=2)
    assert results, "sparse URL must surface via the vector branch"
    assert results[0][0] == "the one matching paragraph"


def test_retrieve_dense_url_keeps_vector_signal_against_denser_competitors() -> None:
    """A URL with plenty of rows still loses every vector hit under a global
    top-K if a competing URL's rows are uniformly closer to the query.
    """
    rows: list[tuple[str, str, int]] = []
    vecs: list[list[float]] = []
    for u in range(4):
        for i in range(225):
            rows.append((f"https://near{u}.example/", f"near {u} {i}", 3))
            vecs.append([1.0, 0.0, 0.0])
    for i in range(100):
        rows.append(("https://target.example/", f"target paragraph {i}", 3))
        vecs.append([0.0, 1.0, 0.0])
    assert len(rows) == 1000

    conn = _build_index(rows, vecs, dim=3)
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    # BM25 contributes nothing, so the vector branch alone must return k rows.
    results = _hybrid_retrieve(
        conn, _fts5_escape("xyzzy"), query_blob, "https://target.example/", k=8
    )
    assert len(results) == 8
    assert all(text.startswith("target paragraph ") for text, _, _ in results)


def test_retrieve_large_corpus_does_not_exceed_vec0_k_limit() -> None:
    """vec0's MATCH k is capped at 4096. A sparse URL in a >4096-row corpus
    must not push k past that cap.
    """
    rows: list[tuple[str, str, int]] = []
    vecs: list[list[float]] = []
    for u in range(4):
        for i in range(1250):
            rows.append((f"https://bulk{u}.example/", f"bulk {u} {i}", 3))
            vecs.append([1.0, 0.0, 0.0])
    for i in range(3):
        rows.append(("https://tiny.example/", f"tiny paragraph {i}", 3))
        vecs.append([0.0, 1.0, 0.0])
    assert len(rows) == 5003

    conn = _build_index(rows, vecs, dim=3)
    query_blob = _vec_to_blob([1.0, 0.0, 0.0])
    results = _hybrid_retrieve(
        conn, _fts5_escape("xyzzy"), query_blob, "https://tiny.example/", k=8
    )
    assert len(results) == 3
    assert all(text.startswith("tiny paragraph ") for text, _, _ in results)


def test_host_sqlite_satisfies_vec0_pushdown_floor() -> None:
    """The rest of this file asserts url-scoped KNN behavior, which is only
    correct on the pushdown path. Pin the floor so a host below it fails here
    rather than producing silently misleading passes elsewhere.
    """
    assert sqlite3.sqlite_version_info >= (3, 38), (
        f"tests assume vec0 rowid pushdown; host SQLite is {sqlite3.sqlite_version}"
    )


def test_build_index_refuses_sqlite_below_3_38(monkeypatch: pytest.MonkeyPatch) -> None:
    """Below 3.38 vec0 cannot consume the rowid IN pre-filter, so the KNN goes
    global again. The verb must raise, not return a plausible wrong answer.
    """
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 37, 2))
    monkeypatch.setattr(sqlite3, "sqlite_version", "3.37.2")
    rows, vecs = _make_rows()
    with pytest.raises(SchemaError) as excinfo:
        _build_index(rows, vecs, dim=3)
    message = str(excinfo.value)
    assert "3.38" in message
    assert "3.37.2" in message


def test_the_lock_gives_the_flake_python_pillow_13_or_newer() -> None:
    """fastembed pulls in pillow, and pillow 12.2.0 carries several 9.8 CVEs.

    The flake builds on python 3.12, so every pillow the lock selects for 3.12
    must be 13 or newer; 3.10, which pillow 13 dropped, may keep 12.x.
    """
    from pathlib import Path

    from packaging.markers import Marker
    from packaging.version import Version

    # tomllib is stdlib from python 3.11; requires-python still admits 3.10.
    tomllib = pytest.importorskip("tomllib")

    # Every python 3.12 patch release on each system flake.nix declares, so a
    # lock that forks pillow by patch release or platform cannot slip past.
    platforms = [
        ("linux", "Linux", "x86_64"),
        ("linux", "Linux", "aarch64"),
        ("darwin", "Darwin", "arm64"),
        ("darwin", "Darwin", "x86_64"),
    ]
    envs = [
        {
            "python_full_version": f"3.12.{patch}",
            "python_version": "3.12",
            "sys_platform": sys_platform,
            "platform_system": platform_system,
            "platform_machine": machine,
        }
        for patch in range(40)
        for sys_platform, platform_system, machine in platforms
    ]
    lock = tomllib.loads((Path(__file__).parent.parent / "uv.lock").read_text())
    chosen = [
        p["version"]
        for p in lock["package"]
        if p["name"] == "pillow"
        and (
            not p.get("resolution-markers")
            or any(Marker(m).evaluate(env) for m in p["resolution-markers"] for env in envs)
        )
    ]
    assert chosen, "uv.lock selects no pillow for python 3.12"
    assert all(Version(v) >= Version("13") for v in chosen), chosen
