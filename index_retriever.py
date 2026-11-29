import json
from bisect import bisect_right
from pathlib import Path


class IndexRetriever:
    """
    Reads postings from the on-disk index without loading the index into memory.

    A term lookup takes two small steps:
      1. lexicon_index.json (the only part kept in memory, one term per block)
         tells us which block of lexicon.txt could hold the term.
      2. Scanning that block of lexicon.txt gives the term's document
         frequency and the byte offset of its line in index.jsonl.
    Reading the postings is then one seek + one line read in index.jsonl.
    """

    def __init__(self, index_dir):
        index_dir = Path(index_dir)
        with (index_dir / "lexicon_index.json").open("r", encoding="utf-8") as f:
            sparse = json.load(f)
        self.block_size = sparse["block"]
        self.block_terms = sparse["terms"]
        self.block_offsets = sparse["offsets"]

        # Binary mode so stored byte offsets work with seek().
        self._lexicon_file = (index_dir / "lexicon.txt").open("rb")
        self._index_file = (index_dir / "index.jsonl").open("rb")

    def lookup(self, term):
        """Return (df, offset in index.jsonl) for term, or None if not indexed."""
        block = bisect_right(self.block_terms, term) - 1
        if block < 0:
            return None

        self._lexicon_file.seek(self.block_offsets[block])
        for _ in range(self.block_size):
            line = self._lexicon_file.readline()
            if not line:
                break
            entry_term, df, offset = line.decode("utf-8").rstrip("\n").split("\t")
            if entry_term == term:
                return int(df), int(offset)
            if entry_term > term:  # lexicon is sorted, so the term is absent
                break
        return None

    def read_postings(self, offset):
        """Return [[doc_id, tf, imp], ...] stored at offset in index.jsonl."""
        self._index_file.seek(offset)
        return json.loads(self._index_file.readline())["postings"]

    def get_postings(self, term):
        """Return the postings for term, or [] if it is not indexed."""
        entry = self.lookup(term)
        return self.read_postings(entry[1]) if entry else []

    def close(self):
        self._lexicon_file.close()
        self._index_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
