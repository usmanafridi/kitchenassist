"""TF-IDF retrieval over the KitchenAssist document store."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass
class Hit:
    doc: dict
    score: float


class TfidfRetriever:
    """Word uni+bigram TF-IDF with sublinear tf; cosine similarity ranking.

    Deterministic: same documents + same query -> same ranking.
    """

    def __init__(self, docs: list):
        self.docs = docs
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                          token_pattern=r"(?u)\b[a-z0-9][a-z0-9\-]+\b", lowercase=True)
        self.matrix = self.vectorizer.fit_transform([self._index_text(d) for d in docs])

    @staticmethod
    def _index_text(doc: dict) -> str:
        # Title is repeated so the dish/SOP name outweighs incidental ingredient words.
        return f"{doc['title']}. {doc['title']}. {doc['text']}"

    def search(self, query: str, k: int = 5, kinds: tuple | None = None) -> list:
        scores = linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()
        order = np.argsort(-scores, kind="stable")
        hits = []
        for i in order:
            if kinds and self.docs[i]["kind"] not in kinds:
                continue
            hits.append(Hit(self.docs[i], float(scores[i])))
            if len(hits) == k:
                break
        return hits
