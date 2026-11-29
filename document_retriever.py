import json
import math
from pathlib import Path


class DocRetriever:
    """Reads the document table (documents.jsonl) written by the indexer."""

    def __init__(self, docs_path):
        self.docs_path = docs_path

    def load(self):
        """
        Return (urls, norms):
            urls:  {doc_id: url}
            norms: {doc_id: length of the document's weight vector}
        """
        urls = {}
        norms = {}

        with open(self.docs_path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                doc_id = int(record["doc_id"])
                urls[doc_id] = record["url"]
                norms[doc_id] = record["norm"]

        return urls, norms


def load_pagerank(index_dir):
    """
    Read pagerank.json (written by page_rank.py) as a prior between 0 and 1.

    Raw PageRank is tiny and very skewed (a few hub pages hold most of it),
    so it is log-scaled: log(1 + pr * N) / log(1 + max_pr * N).
    Returns None if page_rank.py has not been run.
    """
    path = Path(index_dir) / "pagerank.json"
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as f:
        scores = json.load(f)

    n = len(scores)
    top = math.log(1 + max(scores) * n)
    return [math.log(1 + score * n) / top for score in scores]
