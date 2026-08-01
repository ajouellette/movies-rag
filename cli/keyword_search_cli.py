import argparse
import json

from lib.index import InvertedIndex
from lib.keyword_search import build_index, get_idf, get_tf, search


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    build_parser = subparsers.add_parser("build", help="Build movie index")

    tf_parser = subparsers.add_parser("tf", help="Get term frequency")
    tf_parser.add_argument("id", type=int, help="Movie ID")
    tf_parser.add_argument("term", type=str, help="Search term")

    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency")
    idf_parser.add_argument("term", type=str, help="Search term")

    tfidf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF metric")
    tfidf_parser.add_argument("id", type=int, help="Movie ID")
    tfidf_parser.add_argument("term", type=str, help="Search term")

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
        case "tf":
            print(get_tf(args.id, args.term))
        case "idf":
            print(f"{get_idf(args.term):.2f}")
        case "tfidf":
            tf = get_tf(args.id, args.term)
            idf = get_idf(args.term)
            print(f"{tf * idf:.2f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
