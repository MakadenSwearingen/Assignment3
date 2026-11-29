"""
Self-contained tests: build a tiny corpus in a temp dir, index it, search it.
"""

import json

import pytest

import search as search_module
from document_retriever import DocRetriever
from index_retriever import IndexRetriever
from indexer import index_corpus
from query_processor import boolean_and, process_query
from search import search


# Doc ids follow sorted file names: a=0, b=1, c=2, d=3, e=4, f=5.
PAGES = {
    "a.json": (
        "https://example.com/ml#frag",
        "<html><title>Machine Learning</title>"
        "<body>machine learning machine learning research</body></html>",
    ),
    "b.json": (
        "https://example.com/ml-intro",
        "<html><body>An intro to machine learning, plus a lot of other "
        "words about cooking, gardening, travel and music.</body></html>",
    ),
    "c.json": (
        "https://example.com/acm",
        "<html><body><b>ACM</b> student chapter meetings</body></html>",
    ),
    "d.json": (
        "https://example.com/scripts",
        "<html><body>hello<script>var secretjs = 1;</script>"
        "<style>.hiddencss {}</style></body></html>",
    ),
    "e.json": (
        "https://example.com/garden-title",
        "<html><title>Gardening</title><body><p>tips daily</p></body></html>",
    ),
    "f.json": (
        "https://example.com/garden-body",
        "<html><body><p>gardening tips weekly</p></body></html>",
    ),
}


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory):
    corpus = tmp_path_factory.mktemp("corpus")
    domain = corpus / "example_com"
    domain.mkdir()
    for name, (url, html) in PAGES.items():
        (domain / name).write_text(
            json.dumps({"url": url, "content": html, "encoding": "utf-8"}),
            encoding="utf-8",
        )

    out = tmp_path_factory.mktemp("index")
    # One partial per document exercises the merge; a lexicon block of 2
    # spreads the terms over many blocks.
    meta = index_corpus(corpus, out, flush_postings=1, lexicon_block=2)
    assert meta["partial_indexes"] == len(PAGES)
    return out


@pytest.fixture(scope="module")
def loaded(index_dir):
    urls, norms = DocRetriever(index_dir / "documents.jsonl").load()
    with IndexRetriever(index_dir) as retriever:
        yield retriever, urls, norms


def test_process_query_stems_and_lowercases():
    assert process_query("Machine Learning") == ["machin", "learn"]
    assert process_query("ACM") == ["acm"]


def test_boolean_and():
    a = [[1, 2, 0], [3, 1, 0], [5, 1, 0]]
    b = [[3, 4, 0], [5, 2, 0]]
    c = [[5, 1, 0]]
    assert boolean_and([a, b]) == [3, 5]
    assert boolean_and([a, b, c]) == [5]
    assert boolean_and([a, [[9, 1, 0]]]) == []
    assert boolean_and([]) == []


def test_postings_merged_with_important_weight(loaded):
    retriever, _, _ = loaded
    # a.json: "machine" 3 times (once in the title, title weight 3).
    assert retriever.get_postings("machin") == [[0, 3, 3], [1, 1, 0]]
    assert retriever.get_postings("doesnotexist") == []


def test_every_lexicon_term_found_across_blocks(index_dir, loaded):
    retriever, _, _ = loaded
    lines = (index_dir / "lexicon.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        term, df, offset = line.split("\t")
        assert retriever.lookup(term) == (int(df), int(offset))
        assert len(retriever.read_postings(int(offset))) == int(df)
    # Before the first term, between terms, and after the last term.
    for missing in ["0000", "machinx", "zzzz"]:
        assert retriever.lookup(missing) is None


def test_script_and_style_not_indexed(loaded):
    retriever, _, _ = loaded
    assert retriever.get_postings("hello")
    assert retriever.get_postings(process_query("secretjs")[0]) == []
    assert retriever.get_postings(process_query("hiddencss")[0]) == []


def test_doc_retriever_maps_ids_to_urls(loaded):
    _, urls, norms = loaded
    assert set(urls) == set(norms) == set(range(len(PAGES)))
    assert "https://example.com/ml" in urls.values()  # fragment removed
    assert all(n > 0 for n in norms.values())


def test_search_and_semantics_and_ranking(loaded):
    retriever, urls, norms = loaded

    total, results = search("machine learning", retriever, urls, norms)
    assert total == 2
    # The short, focused page outranks the long, diluted one.
    assert results[0][2] == "https://example.com/ml"
    assert results[0][0] >= results[1][0]

    total, results = search("acm", retriever, urls, norms)
    assert results[0][2] == "https://example.com/acm"

    assert search("", retriever, urls, norms) == (0, [])
    assert search("qwertyuiop", retriever, urls, norms) == (0, [])


def test_title_text_ranks_higher(loaded):
    retriever, urls, norms = loaded
    _, results = search("gardening", retriever, urls, norms)
    ranked = [url for _s, _d, url in results]
    assert ranked.index("https://example.com/garden-title") < ranked.index(
        "https://example.com/garden-body"
    )


def test_falls_back_to_partial_matches(loaded, monkeypatch):
    retriever, urls, norms = loaded
    # Typo: "machne" is not indexed, so "learning" alone is used.
    _, results = search("machne learning", retriever, urls, norms)
    assert results[0][2] == "https://example.com/ml"

    # No page has both terms; pages with either one are returned.
    # (Common-term skipping is turned off: in 6 docs, "learn" counts as common.)
    monkeypatch.setattr(search_module, "COMMON_TERM_RATIO", 1.0)
    total, results = search("acm learning", retriever, urls, norms)
    assert total == 3
    assert {url for _s, _d, url in results} == {
        "https://example.com/acm",
        "https://example.com/ml",
        "https://example.com/ml-intro",
    }


def test_common_terms_skipped(loaded, monkeypatch):
    retriever, urls, norms = loaded
    # "machine" is in 2 of 6 docs, "acm" in 1. With a 0.3 cutoff only
    # "acm" is used, so only the ACM page can match.
    monkeypatch.setattr(search_module, "COMMON_TERM_RATIO", 0.3)
    total, results = search("machine acm", retriever, urls, norms)
    assert total == 1
    assert results[0][2] == "https://example.com/acm"


def test_duplicate_urls_collapsed(loaded):
    retriever, urls, norms = loaded
    # Pretend docs 0 and 1 were the same page crawled twice.
    dup_urls = dict(urls)
    dup_urls[1] = dup_urls[0]
    _, results = search("machine learning", retriever, dup_urls, norms)
    assert [url for _s, _d, url in results] == [dup_urls[0]]


def test_top_k_limits_results(loaded):
    retriever, urls, norms = loaded
    _, results = search("machine", retriever, urls, norms, top_k=1)
    assert len(results) == 1
