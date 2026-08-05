from .index import InvertedIndex
from .utils import (
    DEFAULT_SEARCH_LIMIT,
    Movie,
)


def build_index():
    index = InvertedIndex()
    index.build()
    index.save()


def search(
    query: str, score_method: str, limit=DEFAULT_SEARCH_LIMIT, **kwargs
) -> tuple[list[Movie], list[float]]:
    if limit <= 0:
        raise ValueError("limit must be > 0")
    index = InvertedIndex()
    index.load()
    match score_method:
        case "tf-idf":
            score_fn = index.tf_idf
        case "bm25":
            score_fn = index.bm25
        case _:
            raise ValueError(f"Unknown scoring method {score_method}")
    results = index.search(query, score_fn, limit=limit)
    return [index.docmap[i] for i in results.keys()], list(results.values())
