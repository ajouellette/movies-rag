import argparse
import json

from lib.index import InvertedIndex
from lib.keyword_search import build_index, search


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    build_parser = subparsers.add_parser("build", help="Build movie index")

    args = parser.parse_args()

    match args.command:
        case "search":
            print("Searching for:", args.query)
            results = search(args.query)
            for i, result in enumerate(results):
                print(f"{i + 1}. [{result['id']}] {result['title']}")
        case "build":
            print("Building index")
            build_index()
            print("Done!")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
