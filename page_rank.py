#!/usr/bin/env python3
"""
PageRank over the links between indexed pages (extra credit).

Run after indexer.py:
    python page_rank.py <corpus_dir> --index-dir index_data

Writes pagerank.json to the index directory: one score per doc_id
(the scores add up to 1). search.py blends it into the ranking.
"""

import argparse
import json
import warnings
from pathlib import Path
from urllib.parse import urldefrag, urljoin

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning, SoupStrainer

from indexer import MAX_FILE_BYTES, MAX_PAGE_CHARS, find_json_files

# A few pages' content is just a URL or file name; BeautifulSoup warns but parses fine.
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)


def PageRank(corpus_dir, documents_path, damping=0.85, iterations=50):
    # Map URLs to document IDs
    url_to_id = {}
    doc_to_id = {}

    with open(documents_path, "r", encoding="utf-8") as f:
        for line in f:
            document = json.loads(line)
            url = document["url"]
            doc_id = document["doc_id"]

            if url not in url_to_id:
                url_to_id[url] = doc_id

            doc_to_id[doc_id] = url_to_id[url]

    # Initialize the link graph
    link_graph = {doc_id: set() for doc_id in url_to_id.values()}

    # Extract hyperlinks and build the graph
    for page_path in find_json_files(Path(corpus_dir)):
        try:
            # Same size limit as the indexer (huge data dumps are skipped)
            if page_path.stat().st_size > MAX_FILE_BYTES:
                continue
            with page_path.open("r", encoding="utf-8", errors="replace") as f:
                page = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        if not isinstance(page.get("url"), str):
            continue

        url = urldefrag(page["url"])[0]

        if url not in url_to_id:
            continue

        doc_id = url_to_id[url]
        # Only <a> tags are needed, so the parser builds nothing else
        content = str(page.get("content", ""))[:MAX_PAGE_CHARS]
        soup = BeautifulSoup(content, "html.parser", parse_only=SoupStrainer("a"))

        for element in soup.find_all("a", href=True):
            try:
                target_url = urljoin(url, element["href"])
            except ValueError:  # malformed href
                continue
            target_url = urldefrag(target_url)[0]

            if target_url in url_to_id:
                target_id = url_to_id[target_url]

                # Ignore self-links
                if target_id != doc_id:
                    link_graph[doc_id].add(target_id)

    # Initialize PageRank scores: every page starts equal
    n = len(link_graph)
    rank = dict.fromkeys(link_graph, 1.0 / n)

    # Iteratively calculate PageRank (power iteration):
    #   new[p] = (1 - d) / n + d * (rank flowing in from pages linking to p)
    # A page with no links shares its rank with every page (dangling mass).
    for _ in range(iterations):
        dangling = sum(rank[p] for p, links in link_graph.items() if not links)
        new_rank = dict.fromkeys(link_graph, (1 - damping) / n + damping * dangling / n)

        for page, links in link_graph.items():
            if links:
                share = damping * rank[page] / len(links)
                for target in links:
                    new_rank[target] += share

        change = sum(abs(new_rank[p] - rank[p]) for p in link_graph)
        rank = new_rank
        if change < 1e-8:  # converged
            break

    # Return final scores for all document IDs (same-URL copies share a score)
    return {doc_id: rank[canonical] for doc_id, canonical in doc_to_id.items()}


def main():
    parser = argparse.ArgumentParser(description="Compute PageRank for the index.")
    parser.add_argument("corpus", help="Path to the extracted corpus (e.g. DEV)")
    parser.add_argument(
        "--index-dir", default="index_data",
        help="Directory produced by indexer.py (default: index_data)",
    )
    args = parser.parse_args()

    index_dir = Path(args.index_dir)
    scores = PageRank(args.corpus, index_dir / "documents.jsonl")

    with (index_dir / "pagerank.json").open("w", encoding="utf-8") as f:
        json.dump([scores[doc_id] for doc_id in range(len(scores))], f)

    top = sorted(scores, key=scores.get, reverse=True)[:5]
    print(f"PageRank computed for {len(scores)} documents. Top pages (doc_id, score):")
    for doc_id in top:
        print(f"  {doc_id}  {scores[doc_id]:.6f}")


if __name__ == "__main__":
    main()
