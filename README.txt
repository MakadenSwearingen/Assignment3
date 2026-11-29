UCI ICS Search Engine (CS121 Assignment 3, Developer option)
============================================================

A search engine over the ICS web pages in developer.zip, built from scratch:
an indexer that writes an inverted index to disk, and a console search
interface that reads postings from that index on demand.


1. Setup
--------
Requires Python 3.10+.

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
                        postings (default: 250000, about 48 partial indexes)
    --clean             delete the output directory first

Indexing all ~55,000 pages takes a while. It prints a line each time
a partial index is flushed, and a summary at the end (document count, unique
tokens, index size). The same numbers are saved in metadata.json.


3. Search
---------
Interactive prompt:
    python search.py --index-dir index_data

    Search> cristina lopes

    84 matching document(s) for 'cristina lopes' (1.7 ms)
      1. https://www.ics.uci.edu/~hsajnani/  (score 0.1693, doc 40555)
      2. https://www.informatics.uci.edu/explore/faculty-profiles/cristina-lopes/  (score 0.1672, doc 54427)
      3. http://mondego.ics.uci.edu/  (score 0.1543, doc 16892)
      4. https://www.ics.uci.edu/faculty/profiles/view_faculty.php?ucinetid=lopes  (score 0.1513, doc 25512)
      5. https://www.ics.uci.edu/~sjavanma/  (score 0.1413, doc 27732)

    Search> exit

One query, then exit:
    python search.py --index-dir index_data --query "machine learning"

Show more results:
    python search.py --index-dir index_data --top-k 10


4. Tests
--------
    python -m pytest

test_search.py builds a tiny index in a temp folder and needs nothing else.
test_index_retriever.py checks the real index and is skipped if none is found;
point it at your index with the INDEX_DIR environment variable:
    PowerShell:  $env:INDEX_DIR="C:\Users\me\CS121_data\index_data"; python -m pytest


5. How it works
---------------
Files:
    indexer.py            builds the index (parsing, tokenizing, stemming,
                          partial indexes, merge)
    index_retriever.py    finds a term's postings on disk
    document_retriever.py loads doc_id -> URL and doc vector lengths
    query_processor.py    query stemming and Boolean AND
    search.py             ranking and the console interface
    page_rank.py          work in progress (extra credit), not used yet

Indexing:
  - Tokens are alphanumeric sequences, lowercased and Porter-stemmed
    (snowballstemmer's Porter; nltk was dropped because importing it alone
    costs ~90 MB of RAM). No stop words are removed. <script>/<style> content
    is not page text and is skipped.
  - Size limits: files over 5 MB (10 data dumps such as file listings and
    genome data) are skipped, and only the first 1,000,000 characters of a
    page are indexed. Parsing an 89 MB dump would otherwise take over 2 GB.
  - Words in <title>, <h1>-<h3>, <b> and <strong> get extra weight
    (title 3, headings 2, bold 1 per occurrence).
  - Postings are [doc_id, tf, imp]: imp is that extra important-text weight.
  - Once the in-memory index holds 250,000 postings it is written to
    partials/ and cleared. At the end the sorted partials are merged in one streaming pass
    (heapq.merge), so the full index is never held in memory.

Index files (in the output directory):
    index.jsonl         one line per term: {"term", "postings"}
    lexicon.txt         term <TAB> document frequency <TAB> byte offset in index.jsonl
    lexicon_index.json  every 128th lexicon term and where it starts in lexicon.txt
    documents.jsonl     doc_id, URL, and vector length of each document
    metadata.json       index statistics
    partials/           the partial indexes written during indexing

Searching:
  - Memory holds only documents.jsonl and lexicon_index.json (a few MB).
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
  - The best results are popped from a heap, and duplicate URLs are shown
    once. TEST.txt explains how each of these choices was tested.

Measured on the full corpus (55,382 pages indexed, 843,792 unique terms,
index.jsonl 162 MB): indexer peak memory 125 MB, search peak memory about
65 MB, and every test query answered in under 100 ms.
