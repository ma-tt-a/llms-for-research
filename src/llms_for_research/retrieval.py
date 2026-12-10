import math
import re
import unicodedata
from collections import Counter


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("−", "-")
    return re.findall(r"-?\d+(?:\.\d+)?|[^\W\d_]+", text)


class ArticleIndex:
    def __init__(self, blocks):
        self.blocks = blocks
        self.counts = []
        self.lengths = []
        self.df = Counter()
        for block in blocks:
            terms = tokens(f"{block['section']} {block['text']}")
            counts = Counter(terms)
            self.counts.append(counts)
            self.lengths.append(len(terms))
            self.df.update(counts.keys())
        if not blocks or len({block["bid"] for block in blocks}) != len(blocks):
            raise ValueError("Expected article blocks with unique IDs")
        self.avg_length = sum(self.lengths) / len(blocks) or 1

    def search(self, query, limit=8):
        terms = set(tokens(query))
        k1, b = 1.5, 0.75
        scores = []
        for block, counts, length in zip(self.blocks, self.counts, self.lengths):
            norm = k1 * (1 - b + b * length / self.avg_length)
            score = 0.0
            for term in sorted(terms.intersection(counts)):
                df = self.df[term]
                idf = math.log1p((len(self.blocks) - df + 0.5) / (df + 0.5))
                score += idf * counts[term] * (k1 + 1) / (counts[term] + norm)
            scores.append((block, score))
        return sorted(scores, key=lambda pair: pair[1], reverse=True)[:limit]
