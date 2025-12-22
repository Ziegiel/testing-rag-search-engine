import argparse
from lib.hybrid_search import (
    HybridSearch,
    hybrid_search, 
    normalize_scores,
    rrf_hybrid_search
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    normalize_parser = subparsers.add_parser("normalize", help="Normalize a list of scores")
    normalize_parser.add_argument("scores", type=float, nargs='+', help="List of scores to normalize")
    weighted_parser = subparsers.add_parser("weighted-search", help="Perform weighted hybrid search")
    weighted_parser.add_argument("query", type=str, help="Search query")
    weighted_parser.add_argument("--alpha", type=float, default=0.5, help="Weight for BM25 scores (0 to 1)")
    weighted_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")
    rrf_parser = subparsers.add_parser("rrf-search", help="Perform RRF hybrid search (not implemented)")
    rrf_parser.add_argument("query", type=str, help="Search query")
    rrf_parser.add_argument("--k", type=int, default=60, help="RRF k parameter")
    rrf_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")


    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalized_scores = normalize_scores(args.scores)
            for score in normalized_scores:
                print(f"{score:.4f}")

        case "weighted-search":
            hybrid_search(args.query, alpha=args.alpha, limit=args.limit)
        
        case "rrf-search":
            rrf_scores = rrf_hybrid_search(args.query, k=args.k, limit=args.limit)
            
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()