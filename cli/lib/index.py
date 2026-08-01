import os
import pickle
from collections import Counter, defaultdict
from os import path

from .utils import CACHE_PATH, PROJECT_ROOT, Movie, load_movies, tokenize


class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(set)
        self.docmap: dict[int, Movie] = dict()
        self.term_frequencies: dict[int, Counter] = defaultdict(Counter)
        self.index_file = path.join(CACHE_PATH, "index.pkl")
        self.docmap_file = path.join(CACHE_PATH, "docmap.pkl")
        self.term_freq_file = path.join(CACHE_PATH, "term_frequencies.pkl")

    def __add_document(self, doc_id: int, text: str):
        tokens = tokenize(text)
        for token in set(tokens):
            self.index[token].add(doc_id)
        self.term_frequencies[doc_id].update(tokens)

    def build(self):
        movies = load_movies()
        for movie in movies:
            text = f"{movie['title']} {movie['description']}"
            self.__add_document(movie["id"], text)
            self.docmap[movie["id"]] = movie

    def get_documents(self, query_token: str) -> list[int]:
        return sorted(list(self.index.get(query_token, [])))

    def get_tf(self, doc_id: int, query_token: str) -> int:
        return self.term_frequencies[doc_id].get(query_token, 0)

    def save(self) -> None:
        if not path.isdir(CACHE_PATH):
            os.makedirs(CACHE_PATH)
        with open(self.index_file, "wb") as f:
            pickle.dump(self.index, f)
        with open(self.docmap_file, "wb") as f:
            pickle.dump(self.docmap, f)
        with open(self.term_freq_file, "wb") as f:
            pickle.dump(self.term_frequencies, f)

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
        with open(self.index_file, "rb") as f:
            self.index = pickle.load(f)
        with open(self.docmap_file, "rb") as f:
            self.docmap = pickle.load(f)
        with open(self.term_freq_file, "rb") as f:
            self.term_frequencies = pickle.load(f)
