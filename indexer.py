#!/usr/bin/env python3
"""
Indexer: builds the inverted index for the crawled corpus on disk.

Usage:
    python indexer.py <corpus_dir> [-o index_data] [--flush-postings 250000] [--clean]

Files written to the output directory:
    index.jsonl         one line per term: {"term": t, "postings": [[doc_id, tf, imp], ...]}
    lexicon.txt         one line per term: term <TAB> df <TAB> byte offset of its line in index.jsonl
    lexicon_index.json  every LEXICON_BLOCK-th term of lexicon.txt and where it starts
    documents.jsonl     one line per document: {"doc_id", "url", "norm"}
    metadata.json       index statistics
    partials/           partial indexes flushed to disk while indexing
"""

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import shutil
import warnings
from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from time import perf_counter
from urllib.parse import urldefrag

import snowballstemmer
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

# Some pages are XML (feeds, sitemaps); html.parser still reads their text.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

# Porter stemmer. snowballstemmer is used instead of nltk because importing
# nltk loads numpy/scipy (~90 MB of RAM) that we never use.
STEMMER = snowballstemmer.stemmer("porter")

# Extra weight a word gets each time it appears inside one of these tags.
TAG_WEIGHTS = {"title": 3, "h1": 2, "h2": 2, "h3": 2, "b": 1, "strong": 1}

# Code and styling, not page text.
IGNORED_TAGS = ["script", "style", "noscript"]

# Size limits that keep the indexer's memory small. A handful of "pages" are
# 5-90 MB data dumps (file listings, genome data) that would take GBs of RAM
# to parse; they are skipped. For other large pages, like real crawlers, only
# the first MAX_PAGE_CHARS characters are indexed.
MAX_FILE_BYTES = 5_000_000
MAX_PAGE_CHARS = 500_000

# The in-memory index is offloaded to a partial index on disk once it holds
# this many postings (about 15 MB of RAM), so memory use stays bounded.
FLUSH_POSTINGS = 100_000

# One lexicon entry out of every LEXICON_BLOCK is kept in memory by search.
LEXICON_BLOCK = 128

# Pages whose 64-bit SimHash fingerprints differ in at most this many bits
# are near duplicates. On sample domains, every pair within 2 bits shared
# 90%+ of its words, while 3 bits already let through different news posts
# with the same site template.
NEAR_DUP_BITS = 2


def tokenize(text):
    """Return lowercase alphanumeric tokens from text."""
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def stem(token):
    """Porter-stem one token."""
    return STEMMER.stemWord(token)


def count_terms(tokens):
    """Return {stemmed term: count} for tokens. Each distinct word is stemmed once."""
    counts = Counter()
    for word, n in Counter(tokens).items():
        counts[stem(word)] += n
    return counts


def term_weight(tf, imp):
    """Log-scaled weight of a term in a document; important text adds to tf."""
    return 1 + math.log10(tf + imp)


def parse_page(page_path):
    """
    Read one crawled JSON page.

    Returns (url, term counts, important-text weights, text digest,
    SimHash fingerprint), or None if the file is unreadable or too large.
    BeautifulSoup copes with broken HTML.
    """
    try:
        if page_path.stat().st_size > MAX_FILE_BYTES:
            return None
        with page_path.open("r", encoding="utf-8", errors="replace") as f:
            page = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    url = page.get("url")
    if not isinstance(url, str):
        return None
    url = urldefrag(url)[0]  # ignore #fragments

    content = page.get("content", "")
    if not isinstance(content, str):
        content = str(content)
    content = content[:MAX_PAGE_CHARS]

    soup = BeautifulSoup(content, "html.parser")
    for element in soup(IGNORED_TAGS):
        element.decompose()

    # Every word on the page is indexed; no stop words are removed.
    text = soup.get_text(" ", strip=True)
    tokens = tokenize(text)
    term_counts = count_terms(tokens)

    # Words in titles, headings and bold text earn extra weight.
    important = Counter()
    for tag, weight in TAG_WEIGHTS.items():
        for element in soup.find_all(tag):
            tokens_in_tag = tokenize(element.get_text(" ", strip=True))
            for term, n in count_terms(tokens_in_tag).items():
                important[term] += n * weight

    # Fingerprints for duplicate detection: one of the exact text, one
    # (SimHash) that stays almost the same when the text changes a little.
    digest = hashlib.md5(text.encode("utf-8")).digest()
    fingerprint = simhash(shingles(tokens))

    return url, term_counts, important, digest, fingerprint


def shingles(tokens, size=3):
    """The set of word sequences of the given size, e.g. "machine learning research"."""
    return {" ".join(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def simhash(features):
    """
    64-bit SimHash fingerprint of a set of features (here: shingles).

    Each feature is hashed to 64 bits. A fingerprint bit is 1 if more than
    half of the features have that bit set. Pages sharing almost all of their
    shingles get fingerprints that differ in only a few bits.
    """
    # md5, not hash(): Python's hash() of a string changes between runs.
    hashes = [
        int.from_bytes(hashlib.md5(f.encode("utf-8")).digest()[:8], "big")
        for f in features
    ]
    fingerprint = 0
    for bit in range(64):
        if 2 * sum(h >> bit & 1 for h in hashes) > len(hashes):
            fingerprint |= 1 << bit
    return fingerprint


class DuplicateDetector:
    """
    Finds pages whose content was already indexed, so they can be skipped.

    Exact duplicates: identical visible text (same MD5 digest).
    Near duplicates: SimHash fingerprints at most NEAR_DUP_BITS apart.
    Comparing every pair of pages would be far too slow, so each fingerprint
    is cut into 3 bands (22, 21 and 21 bits). Two fingerprints within 2 bits
    of each other must match exactly in at least one band (2 differing bits
    can touch at most 2 bands), so only pages sharing a band are compared.
    """

    BANDS = [(0, 22), (22, 21), (43, 21)]  # (first bit, number of bits)

    def __init__(self):
        self.digests = set()
        self.buckets = [defaultdict(list) for _ in self.BANDS]

    def check(self, digest, fingerprint):
        """Return "exact", "near" or None (new page, which is remembered)."""
        if digest in self.digests:
            return "exact"

        bands = [(fingerprint >> start) & ((1 << size) - 1) for start, size in self.BANDS]
        for bucket, band in zip(self.buckets, bands):
            for other in bucket.get(band, ()):
                if (fingerprint ^ other).bit_count() <= NEAR_DUP_BITS:
                    return "near"

        self.digests.add(digest)
        for bucket, band in zip(self.buckets, bands):
            bucket[band].append(fingerprint)
        return None


def find_json_files(corpus_dir):
    """Yield the JSON pages under corpus_dir one at a time, in a fixed order."""
    for root, dirs, files in os.walk(corpus_dir):
        dirs.sort()  # visit folders in sorted order
        for name in sorted(files):
            if name.endswith(".json"):
                yield Path(root) / name


def document_norm(term_counts, important):
    """Length of the document's weight vector, used for cosine similarity."""
    return math.sqrt(
        sum(
            term_weight(tf, important.get(term, 0)) ** 2
            for term, tf in term_counts.items()
        )
    )


def write_partial_index(index, output_path):
    """Write the in-memory index to disk, one term per line, sorted by term."""
    with output_path.open("w", encoding="utf-8") as f:
        for term in sorted(index):
            f.write(
                json.dumps(
                    {"term": term, "postings": index[term]}, separators=(",", ":")
                )
                + "\n"
            )


def read_partial(path, partial_no):
    """Yield (term, partial_no, postings) for each line of a partial index."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            yield record["term"], partial_no, record["postings"]


def merge_partials(partial_paths, output_dir, lexicon_block=LEXICON_BLOCK):
    """
    Merge the sorted partial indexes into index.jsonl in one streaming pass.

    heapq.merge reads one line at a time from each partial, so only the
    current term's postings are in memory. Partials hold increasing doc_id
    ranges, so joining a term's postings in partial order keeps them sorted.

    Also writes lexicon.txt (term -> df, offset in index.jsonl) and
    lexicon_index.json (every lexicon_block-th term -> offset in lexicon.txt).
    Returns the number of unique terms.
    """
    streams = [read_partial(path, i) for i, path in enumerate(partial_paths)]
    block_terms, block_offsets = [], []
    term_count = 0

    # Binary mode so tell() gives exact byte offsets on every OS.
    with (output_dir / "index.jsonl").open("wb") as index_file, (
        output_dir / "lexicon.txt"
    ).open("wb") as lexicon_file:
        for term, group in groupby(heapq.merge(*streams), key=itemgetter(0)):
            postings = []
            for _term, _partial_no, part in group:
                postings.extend(part)

            if term_count % lexicon_block == 0:
                block_terms.append(term)
                block_offsets.append(lexicon_file.tell())

            lexicon_file.write(
                f"{term}\t{len(postings)}\t{index_file.tell()}\n".encode("utf-8")
            )
            index_file.write(
                (
                    json.dumps(
                        {"term": term, "postings": postings}, separators=(",", ":")
                    )
                    + "\n"
                ).encode("utf-8")
            )
            term_count += 1

    with (output_dir / "lexicon_index.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"block": lexicon_block, "terms": block_terms, "offsets": block_offsets},
            f,
            separators=(",", ":"),
        )

    return term_count


def index_corpus(
    corpus_dir,
    output_dir,
    flush_postings=FLUSH_POSTINGS,
    clean=False,
    lexicon_block=LEXICON_BLOCK,
):
    """Build the full index on disk and return its statistics."""
    corpus_dir = Path(corpus_dir)
    output_dir = Path(output_dir)

    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")

    if clean and output_dir.exists():
        shutil.rmtree(output_dir)

    partial_dir = output_dir / "partials"
    partial_dir.mkdir(parents=True, exist_ok=True)

    # term -> [(doc_id, tf, imp), ...]; docs arrive in id order, so lists stay sorted
    in_memory_index = defaultdict(list)
    postings_in_memory = 0
    partial_paths = []
    document_count = 0
    skipped_count = 0
    duplicates = Counter()  # "exact" / "near" -> pages skipped
    detector = DuplicateDetector()
    start = perf_counter()

    def flush():
        """Offload the in-memory index to a new partial file and clear it."""
        nonlocal postings_in_memory
        path = partial_dir / f"partial_{len(partial_paths):04d}.jsonl"
        write_partial_index(in_memory_index, path)
        partial_paths.append(path)
        in_memory_index.clear()
        postings_in_memory = 0
        print(f"Flushed {path.name} after {document_count} documents")

    documents_path = output_dir / "documents.jsonl"
    with documents_path.open("w", encoding="utf-8") as documents_file:
        for page_path in find_json_files(corpus_dir):
            parsed = parse_page(page_path)
            if parsed is None:
                skipped_count += 1
                continue

            url, term_counts, important, digest, fingerprint = parsed
            kind = detector.check(digest, fingerprint)
            if kind:
                duplicates[kind] += 1
                continue

            doc_id = document_count

            documents_file.write(
                json.dumps(
                    {
                        "doc_id": doc_id,
                        "url": url,
                        "norm": round(document_norm(term_counts, important), 6),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )

            for term, tf in term_counts.items():
                in_memory_index[term].append((doc_id, tf, important.get(term, 0)))
            postings_in_memory += len(term_counts)
            document_count += 1

            if postings_in_memory >= flush_postings:
                flush()

    if document_count == 0:
        raise RuntimeError(f"No JSON pages could be indexed in {corpus_dir}")
    if in_memory_index:
        flush()

    unique_tokens = merge_partials(partial_paths, output_dir, lexicon_block)

    index_files = ["index.jsonl", "lexicon.txt", "lexicon_index.json"]
    index_size_kb = (output_dir / "index.jsonl").stat().st_size / 1024
    total_size_kb = sum((output_dir / name).stat().st_size for name in index_files) / 1024
    elapsed = perf_counter() - start

    metadata = {
        "documents_indexed": document_count,
        "documents_skipped": skipped_count,
        "exact_duplicates": duplicates["exact"],
        "near_duplicates": duplicates["near"],
        "unique_tokens": unique_tokens,
        "index_size_kb": round(index_size_kb, 2),
        "total_index_size_kb": round(total_size_kb, 2),
        "partial_indexes": len(partial_paths),
        "flush_postings": flush_postings,
        "lexicon_block": lexicon_block,
        "build_seconds": round(elapsed, 1),
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print()
    print("===== INDEXING COMPLETE =====")
    print(f"Indexed documents    : {document_count}")
    print(f"Skipped documents    : {skipped_count}")
    print(f"Exact duplicates     : {duplicates['exact']}")
    print(f"Near duplicates      : {duplicates['near']}")
    print(f"Unique stemmed tokens: {unique_tokens}")
    print(f"index.jsonl size (KB): {index_size_kb:.2f}")
    print(f"All index files (KB) : {total_size_kb:.2f}")
    print(f"Partial indexes      : {len(partial_paths)}")
    print(f"Processing time (s)  : {elapsed:.1f}")
    print()

    return metadata


def main():
    parser = argparse.ArgumentParser(description="Build the inverted index.")
    parser.add_argument("corpus", help="Path to the extracted corpus (e.g. DEV)")
    parser.add_argument(
        "-o", "--output", default="index_data",
        help="Directory for the index files (default: index_data)",
    )
    parser.add_argument(
        "--flush-postings", type=int, default=FLUSH_POSTINGS,
        help="Offload a partial index once it holds N postings "
        f"(default: {FLUSH_POSTINGS})",
    )
    parser.add_argument(
        "--clean", action="store_true",
        help="Delete the output directory first",
    )
    args = parser.parse_args()

    if args.flush_postings <= 0:
        parser.error("--flush-postings must be greater than zero")

    index_corpus(args.corpus, args.output, args.flush_postings, args.clean)


if __name__ == "__main__":
    main()
