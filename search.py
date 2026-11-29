#!/usr/bin/env python3
"""
Console search interface.

Usage:
    python search.py                       # interactive Search> prompt
    python search.py --query "acm"         # run one query and exit
    python search.py --index-dir PATH      # use an index built elsewhere
"""

import argparse
import heapq
import math
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from document_retriever import DocRetriever
from index_retriever import IndexRetriever
from query_processor import boolean_and, process_query

# Terms found in more than this fraction of all documents are "common". They
# barely change the ranking and have the longest posting lists to read, so
# they are skipped when the query has rarer terms. A query made only of common
# terms (e.g. "to be or not to be") uses just its MAX_COMMON_TERMS rarest ones.
COMMON_TERM_RATIO = 0.3
MAX_COMMON_TERMS = 3

# Pivoted length normalization. Plain cosine over-rewards very short pages
# (slide frames, image pages), so each doc's length is pulled toward the
# average: norm' = (1 - PIVOT_SLOPE) * average norm + PIVOT_SLOPE * norm.
PIVOT_SLOPE = 0.3


def search(query, retriever, doc_urls, doc_norms, top_k=5):
    """
    Rank documents for a query with tf-idf cosine similarity (lnc.ltc).

    Returns (number of candidate documents, [(score, doc_id, url), ...]),
    best result first.
    """
    num_docs = len(doc_urls)
    pivot = sum(doc_norms.values()) / num_docs  # average document norm
    query_tf = Counter(process_query(query))

    # 1. Look up each term's df and postings location. Unknown terms are dropped.
    entries = {}
    for term in query_tf:
        entry = retriever.lookup(term)
        if entry:
            entries[term] = entry
    if not entries:
        return 0, []

    # 2. Skip common terms (see COMMON_TERM_RATIO). Rarest terms come first.
    by_df = sorted(entries, key=lambda t: entries[t][0])
    rare = [t for t in by_df if entries[t][0] / num_docs <= COMMON_TERM_RATIO]
    terms = rare or by_df[:MAX_COMMON_TERMS]
    posting_lists = [retriever.read_postings(entries[t][1]) for t in terms]

    # 3. Boolean AND first. If that leaves too few results, accept documents
    #    with any of the terms; those matching more terms still rank higher.
    candidates = set(boolean_and(posting_lists))
    if len(candidates) < top_k:
        candidates = {posting[0] for postings in posting_lists for posting in postings}

    # 4. Cosine similarity.
    #    Query weight: (1 + log10 tf) * idf
    #    Doc weight:   1 + log10(tf + imp), divided by the pivoted doc norm,
    #                  where imp is the extra weight from title/heading/bold text.
    scores = dict.fromkeys(candidates, 0.0)
    matched_terms = dict.fromkeys(candidates, 0)
    query_sq_sum = 0.0
    log10 = math.log10  # local name: this loop runs once per posting

    for term, postings in zip(terms, posting_lists):
        idf = log10(num_docs / len(postings))
        q_weight = (1 + log10(query_tf[term])) * idf
        query_sq_sum += q_weight ** 2

        for doc_id, tf, imp in postings:
            if doc_id in scores:
                scores[doc_id] += q_weight * (1 + log10(tf + imp))  # term_weight()
                matched_terms[doc_id] += 1

    query_norm = math.sqrt(query_sq_sum) or 1.0  # 0 if every term has idf 0
    ranked = []
    for d in candidates:
        doc_norm = (1 - PIVOT_SLOPE) * pivot + PIVOT_SLOPE * doc_norms[d]
        # Negated so the smallest tuple is the best: most terms matched,
        # then highest score, then lowest doc_id.
        ranked.append((-matched_terms[d], -scores[d] / (query_norm * doc_norm), d))

    # 5. Pop the best documents off a heap (no need to sort them all).
    #    Pages crawled twice under the same URL appear once.
    heapq.heapify(ranked)
    results = []
    seen_urls = set()
    while ranked and len(results) < top_k:
        _matched, neg_score, doc_id = heapq.heappop(ranked)
        url = doc_urls[doc_id]
        if url not in seen_urls:
            seen_urls.add(url)
            results.append((-neg_score, doc_id, url))

    return len(candidates), results


def print_results(query, total, results, elapsed_ms):
    print(f"\n{total} matching document(s) for '{query}' ({elapsed_ms:.1f} ms)")
    for rank, (score, doc_id, url) in enumerate(results, start=1):
        print(f"  {rank}. {url}  (score {score:.4f}, doc {doc_id})")
    print()


def run_query(query, retriever, doc_urls, doc_norms, top_k):
    """Search, time it, and print the results."""
    start = perf_counter()
    total, results = search(query, retriever, doc_urls, doc_norms, top_k)
    elapsed_ms = (perf_counter() - start) * 1000
    print_results(query, total, results, elapsed_ms)


def main():
    parser = argparse.ArgumentParser(description="UCI ICS search engine")
    parser.add_argument(
        "--index-dir", default="index_data",
        help="Directory produced by indexer.py (default: index_data)",
    )
    parser.add_argument(
        "--top-k", type=int, default=5, help="Results to show (default: 5)"
    )
    parser.add_argument(
        "--query", help="Run a single query and exit instead of prompting"
    )
    args = parser.parse_args()

    index_dir = Path(args.index_dir)
    needed = ["index.jsonl", "lexicon.txt", "lexicon_index.json", "documents.jsonl"]
    if not all((index_dir / name).exists() for name in needed):
        sys.exit(
            f"No index found in '{index_dir}'. Build one first:\n"
            f"  python indexer.py <corpus_dir> --output {index_dir}"
        )

    # Only the document table and the small sparse lexicon stay in memory.
    print("Loading index...")
    start = perf_counter()
    doc_urls, doc_norms = DocRetriever(index_dir / "documents.jsonl").load()
    with IndexRetriever(index_dir) as retriever:
        print(f"Ready: {len(doc_urls)} documents ({perf_counter() - start:.1f} s)\n")

        if args.query is not None:
            run_query(args.query, retriever, doc_urls, doc_norms, args.top_k)
            return

        print("UCI Search Engine")
        print("Type 'exit' to quit.\n")

        while True:
            try:
                query = input("Search> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if query.lower() == "exit":
                break
            if query:
                run_query(query, retriever, doc_urls, doc_norms, args.top_k)


if __name__ == "__main__":
    main()
