"""
Tests for the extra-credit features: duplicate detection, PageRank and the GUI.
Self-contained: builds a tiny corpus and index in a temp dir.
"""

import json

import pytest

from document_retriever import DocRetriever, load_pagerank
from index_retriever import IndexRetriever
from indexer import DuplicateDetector, index_corpus, shingles, simhash
from page_rank import PageRank
from search import open_index, search

# A long page plus an exact copy and a one-word edit of it.
LONG_TEXT = " ".join(f"word{i}" for i in range(2000))
EDITED_TEXT = LONG_TEXT.replace("word1000 ", "changed ")

# Doc ids follow sorted file names. The copies (e, f) are skipped.
PAGES = {
    "a_hub.json": ("https://ex.com/hub",
                   "<title>Hub</title>hub page welcome <a href='/b'>b</a>"),
    "b.json": ("https://ex.com/b",
               "page b about hello world alpha <a href='/hub'>home</a>"),
    "c.json": ("https://ex.com/c",
               "page c about hello world beta <a href='/hub'>home</a>"),
    "d_long.json": ("https://ex.com/long",
                    f"<p>{LONG_TEXT}</p><a href='https://ex.com/hub'>home</a>"),
    "e_copy.json": ("https://ex.com/long-copy",
                    f"<p>{LONG_TEXT}</p><a href='https://ex.com/hub'>home</a>"),
    "f_near.json": ("https://ex.com/long-edited",
                    f"<p>{EDITED_TEXT}</p><a href='https://ex.com/hub'>home</a>"),
}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    corpus = tmp_path_factory.mktemp("corpus")
    domain = corpus / "ex_com"
    domain.mkdir()
    for name, (url, html) in PAGES.items():
        (domain / name).write_text(
            json.dumps({"url": url, "content": html, "encoding": "utf-8"}),
            encoding="utf-8",
        )
    out = tmp_path_factory.mktemp("index")
    meta = index_corpus(corpus, out)
    return corpus, out, meta


def test_simhash_similarity():
    tokens = LONG_TEXT.split()
    edited = EDITED_TEXT.split()
    other = [f"other{i}" for i in range(2000)]
    base = simhash(shingles(tokens))
    assert base == simhash(shingles(tokens))  # stable
    assert (base ^ simhash(shingles(edited))).bit_count() <= 2
    assert (base ^ simhash(shingles(other))).bit_count() > 10


def test_duplicate_detector():
    detector = DuplicateDetector()
    assert detector.check(b"digest1", 0b1010) is None
    assert detector.check(b"digest1", 0b1111) == "exact"
    assert detector.check(b"digest2", 0b1011) == "near"  # 1 bit away
    assert detector.check(b"digest3", (1 << 64) - 1) is None  # far away


def test_duplicates_skipped_when_indexing(built):
    _, out, meta = built
    assert meta["exact_duplicates"] == 1
    assert meta["near_duplicates"] == 1
    assert meta["documents_indexed"] == 4
    urls, _ = DocRetriever(out / "documents.jsonl").load()
    assert sorted(urls.values()) == [
        "https://ex.com/b", "https://ex.com/c", "https://ex.com/hub", "https://ex.com/long",
    ]


def test_pagerank_favors_linked_page(built):
    corpus, out, _ = built
    scores = PageRank(corpus, out / "documents.jsonl")
    assert sum(scores.values()) == pytest.approx(1.0)
    # Docs: 0=hub, 1=b, 2=c, 3=long. b, c and long all link to the hub.
    assert max(scores, key=scores.get) == 0
    assert scores[1] > scores[2]  # b is linked from the hub, c is not


def test_pagerank_prior_breaks_ties(built, tmp_path):
    _, out, _ = built
    urls, norms = DocRetriever(out / "documents.jsonl").load()
    with IndexRetriever(out) as retriever:
        # b and c score the same for "hello"; the lower doc_id (b) wins a tie.
        _, results = search("hello", retriever, urls, norms)
        assert results[0][2] == "https://ex.com/b"
        # With a higher PageRank prior, c comes first instead.
        _, results = search("hello", retriever, urls, norms, pagerank=[0, 0, 1, 0])
        assert results[0][2] == "https://ex.com/c"


def test_load_pagerank_scales_to_one(tmp_path):
    assert load_pagerank(tmp_path) is None
    (tmp_path / "pagerank.json").write_text("[0.1, 0.2, 0.7]")
    prior = load_pagerank(tmp_path)
    assert prior[2] == pytest.approx(1.0)
    assert 0 < prior[0] < prior[1] < prior[2]


def test_gui_runs_a_search(built):
    tk = pytest.importorskip("tkinter")
    from gui import SearchApp

    _, out, _ = built
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    engine = open_index(out)
    try:
        app = SearchApp(root, engine)
        app.query.set("hello")
        app.run_search()
        assert app.results.size() == 2
        assert app.urls[0] == "https://ex.com/b"
        assert "2 matching" in app.status.get()
    finally:
        root.destroy()
        engine[0].close()
