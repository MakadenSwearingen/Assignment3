UCI ICS Search Engine (CS121 Assignment 3, Developer option)
============================================================

A search engine over the ICS web pages in developer.zip, built from scratch:
  1. indexer.py    builds an inverted index on disk (and removes duplicates)
  2. page_rank.py  computes PageRank from the links between pages (optional)
  3. search.py     console search interface, or
     gui.py        the same search in a desktop window (tkinter)
Search reads postings from the index on disk for each query.


1. Setup
--------
Requires Python 3.10+ (tkinter is included with the standard Windows/macOS
installers).

    pip install -r requirements.txt

Unzip the corpus somewhere outside the repository (it is about 2.8 GB
unzipped). It contains one folder per domain under DEV/:

    <somewhere>/DEV/aiclub_ics_uci_edu/<hash>.json
    ...


2. Build the index
------------------
    python indexer.py <path to DEV> --output index_data --clean

Example:
    python indexer.py C:\Users\me\CS121_data\developer\DEV --output C:\Users\me\CS121_data\index_data --clean

Options:
    --output DIR        where the index files go (default: index_data)
    --flush-postings N  offload a partial index to disk once it holds N
                        postings (default: 100000)
    --clean             delete the output directory first

Indexing takes about 15-30 minutes. It prints a line each time a partial
index is flushed, and a summary at the end (documents, duplicates removed,
unique tokens, index size). The same numbers are saved in metadata.json.


3. Compute PageRank (optional, ~4 minutes)
------------------------------------------
    python page_rank.py <path to DEV> --index-dir index_data

This writes index_data/pagerank.json. Search uses it automatically when it
exists; without it, ranking is tf-idf only.


4. Search
---------
Console, interactive:
    python search.py --index-dir index_data

    Search> cristina lopes

    60 matching document(s) for 'cristina lopes' (1.3 ms)
      1. https://www.informatics.uci.edu/explore/faculty-profiles/cristina-lopes/  (score 0.1787, doc 45963)
      2. https://www.ics.uci.edu/~hsajnani/  (score 0.1787, doc 33444)
      3. http://mondego.ics.uci.edu/  (score 0.1694, doc 11598)
      4. https://www.informatics.uci.edu/explore/facts-figures/  (score 0.1668, doc 46064)
      5. https://www.ics.uci.edu/faculty/profiles/view_faculty.php?ucinetid=lopes  (score 0.1618, doc 19250)

    Search> exit

Console, one query then exit:
    python search.py --index-dir index_data --query "machine learning"

Show more results:
    python search.py --index-dir index_data --top-k 10

Desktop window (GUI):
    python gui.py --index-dir index_data
Type a query and press Enter (or click Search). Double-click a result to
open it in your browser. "Results" sets how many are shown.


5. Tests
--------
    python -m pytest

test_search.py and test_extras.py build tiny indexes in a temp folder and
need nothing else (test_extras.py covers duplicates, PageRank and the GUI).
test_index_retriever.py checks the real index and is skipped if none is
found; point it at your index with the INDEX_DIR environment variable:
    PowerShell:  $env:INDEX_DIR="C:\Users\me\CS121_data\index_data"; python -m pytest


6. How it works
---------------
Files:
    indexer.py            builds the index (parsing, tokenizing, stemming,
                          duplicate removal, partial indexes, merge)
    page_rank.py          PageRank over the link graph (extra credit)
    index_retriever.py    finds a term's postings on disk
    document_retriever.py loads doc_id -> URL, doc vector lengths, PageRank
    query_processor.py    query stemming and Boolean AND
    search.py             ranking and the console interface
    gui.py                desktop interface (extra credit)

Indexing:
  - Tokens are alphanumeric sequences, lowercased and Porter-stemmed
    (snowballstemmer's Porter; nltk was dropped because importing it alone
    costs ~90 MB of RAM). No stop words are removed. <script>/<style> content
    is not page text and is skipped.
  - Size limits: files over 5 MB (10 data dumps such as file listings and
    genome data) are skipped, and only the first 500,000 characters of a
    page are indexed. Parsing an 89 MB dump would otherwise take over 2 GB.
  - Words in <title>, <h1>-<h3>, <b> and <strong> get extra weight
    (title 3, headings 2, bold 1 per occurrence).
  - Duplicates (extra credit) are skipped before a page gets a doc_id:
      exact: same MD5 of the visible text;
      near:  64-bit SimHash of the page's 3-word shingles within 2 bits of an
             earlier page (found by splitting fingerprints into 3 bands, so
             pages are not compared all-pairs).
  - Postings are [doc_id, tf, imp]: imp is that extra important-text weight.
  - Once the in-memory index holds 100,000 postings it is written to
    partials/ and cleared. At the end the sorted partials are merged in one
    streaming pass (heapq.merge), so the full index is never held in memory.

Index files (in the output directory):
    index.jsonl         one line per term: {"term", "postings"}
    lexicon.txt         term <TAB> document frequency <TAB> byte offset in index.jsonl
    lexicon_index.json  every 128th lexicon term and where it starts in lexicon.txt
    documents.jsonl     doc_id, URL, and vector length of each document
    pagerank.json       PageRank of each doc_id (written by page_rank.py)
    metadata.json       index statistics
    partials/           the partial indexes written during indexing

Searching:
  - Memory holds only documents.jsonl, pagerank.json and lexicon_index.json.
    For each query term: binary search lexicon_index.json, scan at most 128
    lines of lexicon.txt, then seek to the term's line in index.jsonl.
  - Very common terms (in over 30% of pages) are skipped when the query
    has rarer terms. If every term is common, only the 3 rarest are used.
  - Boolean AND first. If fewer than top-k pages contain every term, pages
    with some of the terms are added, ranked by how many terms they match.
  - Score: tf-idf cosine similarity (lnc.ltc). A document's term weight is
    1 + log10(tf + imp), so important text counts more. Document length uses
    pivoted normalization (0.7 * average + 0.3 * own length), so tiny pages
    do not win just for being short.
  - PageRank (extra credit) adds 0.05 * a log-scaled 0-1 PageRank prior to
    the score, so well-linked pages (home and profile pages) rise.
  - The best results are popped from a heap, and duplicate URLs are shown
    once. TEST.txt explains how each of these choices was tested.

PageRank: power iteration with damping 0.85 over links between indexed
pages. Pages with no outgoing links share their rank with every page.

Measured on the full corpus:
    pages indexed        46,303  (11 too large; 4,640 exact and 4,439 near
                                   duplicates removed)
    unique terms         719,127
    index.jsonl          117 MB  (132 MB with lexicon files), 83 partials
    peak memory          indexer 115 MB, page_rank.py 104 MB, search ~55 MB
    query time           every test query under 50 ms
