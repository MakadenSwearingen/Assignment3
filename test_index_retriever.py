"""
Tests against the real index built from the developer corpus.

Point INDEX_DIR at the index directory if it is not ./index_data, e.g.
    INDEX_DIR=C:/Users/you/CS121_data/index_data python -m pytest
Skipped automatically when no index exists.
"""

import os
from pathlib import Path

import pytest

from index_retriever import IndexRetriever


INDEX_DIR = Path(os.environ.get("INDEX_DIR", "index_data"))

pytestmark = pytest.mark.skipif(
    not (INDEX_DIR / "lexicon_index.json").exists(), reason=f"no index at {INDEX_DIR}"
)


@pytest.fixture(scope="module")
def retriever():
    with IndexRetriever(INDEX_DIR) as r:
        yield r


def test_existing_term(retriever):
    df, _offset = retriever.lookup("machin")
    postings = retriever.get_postings("machin")

    assert len(postings) == df > 0
    for posting in postings:
        assert len(posting) == 3  # [doc_id, tf, imp]
        assert all(isinstance(value, int) for value in posting)


def test_postings_sorted_by_doc_id(retriever):
    doc_ids = [posting[0] for posting in retriever.get_postings("learn")]
    assert doc_ids == sorted(doc_ids)


def test_nonexistent_term(retriever):
    assert retriever.lookup("thisworddefinitelydoesnotexist") is None
    assert retriever.get_postings("thisworddefinitelydoesnotexist") == []
