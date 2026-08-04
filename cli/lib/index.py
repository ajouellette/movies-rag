import math
import os
import pickle
from collections import Counter, defaultdict
from os import path

from .utils import (
    BM25_B,
    BM25_K1,
    CACHE_PATH,
    Movie,
    load_movies,
    tokenize,
)


class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(set)
        self.docmap: dict[int, Movie] = dict()
        self.term_frequencies: dict[int, Counter] = defaultdict(Counter)
        self.doc_lengths: dict[int, int] = dict()
        self.index_file = path.join(CACHE_PATH, "index.pkl")
        self.docmap_file = path.join(CACHE_PATH, "docmap.pkl")
        self.term_freq_file = path.join(CACHE_PATH, "term_frequencies.pkl")
        self.doc_length_file = path.join(CACHE_PATH, "doc_lengths.pkl")

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize(text)
        for token in set(tokens):
            self.index[token].add(doc_id)
        self.term_frequencies[doc_id].update(tokens)
        self.doc_lengths[doc_id] = len(tokens)

    def __get_avg_doc_length(self) -> float:
        if len(self.doc_lengths) == 0:
            return 0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def build(self) -> None:
        movies = load_movies()
        for movie in movies:
            text = f"{movie['title']} {movie['description']}"
            self.__add_document(movie["id"], text)
            self.docmap[movie["id"]] = movie

    def get_documents(self, query_token: str) -> list[int]:
        return sorted(list(self.index.get(query_token, [])))

    def get_tf(self, doc_id: int, query_token: str) -> int:
        return self.term_frequencies[doc_id].get(query_token, 0)

    def get_idf(self, query_token: str) -> float:
        N = len(self.docmap)
        df = len(self.get_documents(query_token))
        return math.log((1 + N) / (1 + df))

    def tf_idf(self, doc_id: int, query_token: str) -> float:
        return self.get_tf(doc_id, query_token) * self.get_idf(query_token)

    def get_bm25_tf(
        self, doc_id: int, query_token: str, k1: float = BM25_K1, b: float = BM25_B
    ) -> float:
        length_norm = 1 - b + b * self.doc_lengths[doc_id] / self.__get_avg_doc_length()
        tf = self.get_tf(doc_id, query_token)
        return tf * (1 + k1) / (tf + k1 * length_norm)

    def get_bm25_idf(self, query_token: str) -> float:
        N = len(self.docmap)
        df = len(self.get_documents(query_token))
        return math.log((0.5 + N - df) / (0.5 + df) + 1)

    def bm25(
        self, doc_id: int, query_token: str, k1: float = BM25_K1, b: float = BM25_B
    ) -> float:
        return self.get_bm25_tf(doc_id, query_token, k1, b) * self.get_bm25_idf(
            query_token
        )

    def search(self, query: str, score_fn, limit: int) -> dict[int, float]:
        query_tokens = tokenize(query)
        scores: dict[int, float] = dict()
        for doc_id in self.docmap.keys():
            scores[doc_id] = 0
            for token in query_tokens:
                scores[doc_id] += score_fn(doc_id, token)
        matches = sorted(scores, key=lambda i: scores[i], reverse=True)[:limit]
        return {i: scores[i] for i in matches if scores[i] > 0}

    def save(self) -> None:
        if not path.isdir(CACHE_PATH):
            os.makedirs(CACHE_PATH)
        with open(self.index_file, "wb") as f:
            pickle.dump(self.index, f)
        with open(self.docmap_file, "wb") as f:
            pickle.dump(self.docmap, f)
        with open(self.term_freq_file, "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open(self.doc_length_file, "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self) -> None:
        if not path.isfile(self.index_file):
            raise RuntimeError(
                f"Missing index file: {self.index_file}\nTry building the index"
            )
        if not path.isfile(self.docmap_file):
            raise RuntimeError(
                f"Missing docmap file: {self.docmap_file}\nTry building the index"
            )
        if not path.isfile(self.term_freq_file):
            raise RuntimeError(
                f"Missing term frequencies file: {self.term_freq_file}\nTry building the index"
            )
        if not path.isfile(self.doc_length_file):
            raise RuntimeError(
                f"Missing doc lengths file: {self.doc_length_file}\nTry building the index"
            )
        with open(self.index_file, "rb") as f:
            self.index = pickle.load(f)
        with open(self.docmap_file, "rb") as f:
            self.docmap = pickle.load(f)
        with open(self.term_freq_file, "rb") as f:
            self.term_frequencies = pickle.load(f)
        with open(self.doc_length_file, "rb") as f:
            self.doc_lengths = pickle.load(f)
