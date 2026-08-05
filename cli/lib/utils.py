import json
import string
from os import path
from typing import TypedDict

from nltk.stem import PorterStemmer

PROJECT_ROOT = path.dirname(path.dirname(path.dirname(__file__)))
DATA_PATH = path.join(PROJECT_ROOT, "data", "movies.json")
CACHE_PATH = path.join(PROJECT_ROOT, "cache")
STOPWORDS_PATH = path.join(PROJECT_ROOT, "data", "stopwords.txt")
DEFAULT_SEARCH_LIMIT = 5
BM25_K1 = 1.5
BM25_B = 0.75


class Movie(TypedDict):
    id: int
    title: str
    description: str


def load_movies() -> list[Movie]:
    with open(DATA_PATH) as f:
        movies = json.load(f)["movies"]
    return movies


def remove_punctuation(s: str) -> str:
    for p in string.punctuation:
        s = s.replace(p, "")
    return s


def tokenize(s: str) -> list[str]:
    stemmer = PorterStemmer()
    return list(
        map(
            stemmer.stem,
            filter(lambda s: s not in STOPWORDS, remove_punctuation(s.lower()).split()),
        )
    )


def tokenize_single_term(s: str) -> str:
    tokens = tokenize(s)
    if len(tokens) != 1:
        raise ValueError(f"{s} does not consist of a single token")
    return tokens[0]


with open(STOPWORDS_PATH) as f:
    STOPWORDS = remove_punctuation(f.read().lower()).splitlines()
