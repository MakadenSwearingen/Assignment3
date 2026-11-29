from indexer import stem, tokenize


def process_query(query):
    """Turn a raw query string into lowercase, stemmed tokens (same as the indexer)."""
    return [stem(token) for token in tokenize(query)]


def boolean_and(posting_lists):
    """
    Return the sorted doc_ids that appear in every posting list.

    Starts from the shortest list so the working set stays small.
    """
    if not posting_lists:
        return []

    ordered = sorted(posting_lists, key=len)
    doc_ids = {posting[0] for posting in ordered[0]}

    for postings in ordered[1:]:
        doc_ids &= {posting[0] for posting in postings}
        if not doc_ids:  # nothing left can match
            return []

    return sorted(doc_ids)
