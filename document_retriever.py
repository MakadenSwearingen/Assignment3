import json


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
