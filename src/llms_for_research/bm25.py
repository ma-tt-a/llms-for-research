"""BM25 ranking used by the one-pass baseline."""

import math
import re
from collections import Counter


def terms(text):
    return re.findall(r"[^\W_]+(?:\.\d+)?", text.casefold())


def bm25(query, blocks):
    """Return indices ranked by relevance, breaking ties by corpus order."""
    if not blocks:
        return []
    docs = [Counter(terms(block["section"] + " " + block["text"])) for block in blocks]
    lengths = [sum(doc.values()) for doc in docs]
    avg = max(sum(lengths) / len(blocks), 1)
    scores = [0.0] * len(docs)
    for term in sorted(set(terms(query))):
        df = sum(term in doc for doc in docs)
        idf = math.log1p((len(docs) - df + 0.5) / (df + 0.5))
        for i, doc in enumerate(docs):
            tf = doc[term]
            scores[i] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * lengths[i] / avg))
    return sorted(range(len(docs)), key=lambda i: -scores[i])
