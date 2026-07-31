from .utils import DEFAULT_SEARCH_LIMIT, Movie, load_movies, tokenize


def search(query: str, limit=DEFAULT_SEARCH_LIMIT) -> list[Movie]:
    results = []
    movies = load_movies()
    query_tokens = tokenize(query)
    print(query_tokens)
    for movie in movies:
        title_tokens = tokenize(movie["title"])
        match = False
        for query_token in query_tokens:
            for title_token in title_tokens:
                if query_token in title_token:
                    match = True
                    results.append(movie)
                    break
            if match:
                break

        if len(results) >= limit:
            break
    return results
