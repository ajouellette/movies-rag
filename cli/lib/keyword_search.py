import math

from .index import InvertedIndex
from .utils import (
    DEFAULT_SEARCH_LIMIT,
    Movie,
    load_movies,
    tokenize,
    tokenize_single_term,
)


def search(query: str, limit=DEFAULT_SEARCH_LIMIT) -> list[Movie]:
    result_ids = set()
    index = InvertedIndex()
    index.load()
    query_tokens = tokenize(query)
    for token in query_tokens:
        match_ids = index.get_documents(token)
        for match_id in match_ids:
            if len(result_ids) < limit:
                result_ids.add(match_id)
        if len(result_ids) >= limit:
            break
    return [index.docmap[i] for i in result_ids]


def build_index():
    index = InvertedIndex()
    index.build()
    index.save()


def get_tf(movie_id: int, term: str) -> int:
    token = tokenize_single_term(term)
    index = InvertedIndex()
    index.load()
    return index.get_tf(movie_id, token)


def get_idf(term: str) -> float:
    token = tokenize_single_term(term)
    print(token)
    index = InvertedIndex()
    index.load()
    return math.log((1 + len(index.docmap)) / (1 + len(index.get_documents(token))))
