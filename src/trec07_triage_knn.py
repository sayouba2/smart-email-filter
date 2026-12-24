"""Local e-mail triage with the KNN–Word2Vec model from notebook 03."""

import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from trec07_data import _html_to_text, _normalize


_K = 5
_MIN_COVERAGE = 0.25
_MIN_DISTINCT_TERMS = 2
_KEYWORD_COUNT = 5
_HTML_PREFIX = re.compile(r"\s*<(?:!doctype\s+html|html|head|body|div|p|table|span|a)\b", re.IGNORECASE)
_CONTACTS = re.compile(r"\b(?:https?://|www\.)\S+|\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.IGNORECASE)
_STOP_WORDS = ENGLISH_STOP_WORDS | {
    "amp", "com", "http", "https", "mailto", "net", "nbsp", "org", "www",
}


def _message_text(subject: str, body: str) -> str:
    if _HTML_PREFIX.match(body):
        body, _ = _html_to_text(body)
    return " ".join(part for part in (_normalize(subject), _normalize(body)) if part)


def _document_vectors(word_counts, embeddings):
    totals = np.asarray(word_counts.sum(axis=1)).ravel()[:, np.newaxis]
    pooled = word_counts @ embeddings
    np.divide(pooled, totals, out=pooled, where=(totals > 0))
    return pooled


class TriageKNN:
    """Provide classifier evidence and TF-IDF keywords without an API call."""

    def __init__(self, bow, tfidf, embeddings, x_train_bow, y_train):
        self._bow = bow
        self._tfidf = tfidf
        self._embeddings = np.asarray(embeddings, dtype=np.float32)
        self._analyze = bow.build_analyzer()
        self._feature_names = bow.get_feature_names_out()
        labels = np.asarray(y_train)
        train_counts = x_train_bow.tocsr()

        if (
            self._embeddings.ndim != 2
            or self._embeddings.shape[0] != len(self._feature_names)
            or train_counts.shape[1] != len(self._feature_names)
            or labels.shape != (train_counts.shape[0],)
        ):
            raise ValueError("Les comptages, le vocabulaire, les vecteurs et les classes doivent être alignés.")
        if not np.isfinite(self._embeddings).all():
            raise ValueError("Les vecteurs Word2Vec doivent être finis.")

        usable = np.diff(train_counts.indptr) > 0
        self._labels = labels[usable]
        if len(self._labels) < _K or set(self._labels) != {"ham", "spam"}:
            raise ValueError("L’entraînement doit fournir au moins cinq messages avec les classes ham et spam.")

        self._knn = KNeighborsClassifier(
            n_neighbors=_K, metric="cosine", algorithm="brute", weights="uniform", n_jobs=4
        )
        self._knn.fit(_document_vectors(train_counts[usable], self._embeddings), self._labels)

    def classify(self, subject: str, body: str) -> dict[str, str | int | float | None]:
        text = _message_text(subject, body)
        counts = self._bow.transform([text]).tocsr()
        total_tokens = len(self._analyze(text))
        known_tokens = int(counts.sum())
        coverage = known_tokens / total_tokens if total_tokens else 0.0
        vector = _document_vectors(counts, self._embeddings)

        spam_votes = ham_votes = 0
        mean_distance = None
        if np.any(vector):
            with threadpool_limits(limits=1, user_api="blas"):
                distances, positions = self._knn.kneighbors(vector)
            spam_votes = int(np.count_nonzero(self._labels[positions[0]] == "spam"))
            ham_votes = _K - spam_votes
            mean_distance = float(distances[0].mean())

        if mean_distance is None:
            action = "a_verifier"
            reason = "Le vecteur Word2Vec de ce message est nul."
        elif counts.nnz < _MIN_DISTINCT_TERMS or coverage < _MIN_COVERAGE:
            action = "a_verifier"
            reason = f"Le vocabulaire reconnu couvre {100 * coverage:.0f} % des occurrences et {counts.nnz} termes distincts."
        elif spam_votes >= 4:
            action = "spam"
            reason = f"{spam_votes} voisins sur {_K} appartiennent à la classe spam."
        elif ham_votes >= 4:
            action = "boite_reception"
            reason = f"{ham_votes} voisins sur {_K} appartiennent à la classe des e-mails légitimes."
        else:
            action = "a_verifier"
            reason = f"Le vote est partagé entre {spam_votes} spams et {ham_votes} e-mails légitimes."

        return {
            "recommended_action": action,
            "spam_votes": spam_votes,
            "ham_votes": ham_votes,
            "coverage": coverage,
            "known_tokens": known_tokens,
            "total_tokens": total_tokens,
            "mean_distance": mean_distance,
            "reason": reason,
        }

    def keywords(self, subject: str, body: str) -> list[str]:
        # Remove addresses and links before ranking keyword candidates.
        text = _CONTACTS.sub(" ", _message_text(subject, body))
        weights = self._tfidf.transform(self._bow.transform([text])).tocsr()
        terms = [(str(self._feature_names[index]), weight) for index, weight in zip(weights.indices, weights.data)]
        ranked = sorted(terms, key=lambda pair: (-pair[1], pair[0]))
        return [
            term for term, _ in ranked
            if 3 <= len(term) <= 32 and term.isalpha() and term not in _STOP_WORDS
        ][:_KEYWORD_COUNT]
