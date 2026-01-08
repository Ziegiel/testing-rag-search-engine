import argparse
import logging
from lib.hybrid_search import (
    hybrid_search, 
    normalize_scores,
    rrf_hybrid_search,
    rerank_results,
    evaluate
    )

from lib.test_gemini import (
    gemini_fix_spelling,
    gemini_rewrite_query, 
    gemini_expand_query,
    
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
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
    rrf_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Enhancement method to apply to the query")
    rrf_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], help="Reranking method to use for ranking search results")
    rrf_parser.add_argument("--evaluate", action="store_true", help="Evaluate search performance against golden dataset")


    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    # else:
        # logging.getLogger().setLevel(logging.INFO)

    match args.command:
        case "normalize":
            normalized_scores = normalize_scores(args.scores)
            for score in normalized_scores:
                print(f"{score:.4f}")

        case "weighted-search":
            hybrid_search(args.query, alpha=args.alpha, limit=args.limit)
        
        case "rrf-search":
            logger.info(f"Running RRF search with query: {args.query}, k={args.k}, limit={args.limit}, enhance={args.enhance}, rerank_method={args.rerank_method}")

            logging.debug("Initial query: '%s'", args.query)

            if not args.enhance and not args.rerank_method:
                results = rrf_hybrid_search(args.query, k=args.k, limit=args.limit)
                # return

            if args.enhance == "spell":
                args.query = gemini_fix_spelling(args.query)
                logging.debug("Query after spelling fix: '%s'", args.query)

            if args.enhance == "rewrite":
                args.query = gemini_rewrite_query(args.query)
                logging.debug("Query after rewrite: '%s'", args.query)

            if args.enhance == "expand":       
                args.query = gemini_expand_query(args.query)
                logging.debug("Query after expansion: '%s'", args.query)

            if not args.rerank_method:
                logging.debug("RRF search results without reranking:")
                results = rrf_hybrid_search(args.query, k=args.k, limit=args.limit)
                logging.debug("RRF results (top 10 ids): %s", tuple((result["id"], result["title"]) for result in results[:10]))

            if args.rerank_method == "individual":
                logging.debug("Performing individual reranking of RRF results.")
                results = rrf_hybrid_search(args.query, k=args.k, limit=args.limit * 5, supress_output=True)
                logging.debug("RRF results before individual reranking (top 10 ids): %s", tuple((result["id"], result["title"]) for result in results[:10]))
                results = rerank_results(results, args.query, method="individual", limit=args.limit)
                logging.debug("RRF results after individual reranking (top 10 ids): %s", tuple((result["id"], result["title"]) for result in results[:10]))

            if args.rerank_method == "batch":
                logging.debug("Performing batch reranking of RRF results.")
                results = rrf_hybrid_search(args.query, k=args.k, limit=args.limit * 5, supress_output=True)
                logging.debug("RRF results before batch reranking (top 10 ids): %s", tuple((result["id"], result["title"]) for result in results[:10]))
                results = rerank_results(results, args.query, method="batch", limit=args.limit)
                logging.debug("RRF results after batch reranking (top 10 ids): %s", tuple((result["id"], result["title"]) for result in results[:10]))

            if args.rerank_method == "cross_encoder":
                logging.debug("Performing cross-encoder reranking of RRF results.")
                results = rrf_hybrid_search(args.query, k=args.k, limit=args.limit * 5, supress_output=True)
                logging.debug("RRF results before cross-encoder reranking (top 10 ids): %s", tuple((result["id"], result["title"]) for result in results[:10]))
                results = rerank_results(results, args.query, method="cross-encoder", limit=args.limit)
                logging.debug("RRF results after cross-encoder reranking (top 10 ids): %s", tuple((result["id"], result["title"]) for result in results[:10]))
                
            if args.evaluate:
                logging.debug("Evaluating search performance against golden dataset.")
                evaluate(args.query, results)
                

        case _:
            parser.print_help()

logging.basicConfig(
    level=logging.INFO,          # or DEBUG if you want more detail
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    main()