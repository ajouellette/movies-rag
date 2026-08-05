import argparse

from lib.keyword_search import build_index, search
from lib.utils import DEFAULT_SEARCH_LIMIT


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    build_parser = subparsers.add_parser("build", help="Build movie index")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument(
        "-r",
        "--ranking",
        type=str,
        default="bm25",
        choices=["bm25", "tf-idf"],
        help="Method used to rank search results (default: %(default)s)",
    )
    search_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_SEARCH_LIMIT,
        help="Max number of search results to return (default: %(default)s)",
    )

    args = parser.parse_args()

    match args.command:
        case "search":
            print("Searching for:", args.query)
            movies, scores = search(args.query, args.ranking, limit=args.limit)
            for i, movie in enumerate(movies):
                print(
                    f"{i + 1}. ({movie['id']}) {movie['title']} - Score: {scores[i]:.2f}"
                )
            if len(movies) == 0:
                print("No results found")
        case "build":
            print("Building index")
            build_index()
            print("Done!")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
