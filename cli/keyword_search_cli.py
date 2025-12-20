#!/usr/bin/env python3

import argparse
import os
from lib.keyword_search import search_movies, InvertedIndex
from lib.search_utils import BM25_K1, BM25_B

def check_cache() -> None:
    if not (
        os.path.exists("cache/index.pkl") 
        and os.path.exists("cache/docmap.pkl") 
        and os.path.exists("cache/term_frequency.pkl")
        and os.path.exists("cache/doclengths.pkl")
        ):
        raise Exception("Error: Inverted index not found. Please build the index first using the 'build' command.")

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")
    subparsers.add_parser("build", help="Build inverted index")
    tf_parser = subparsers.add_parser("tf", help="Get term frequency for a document and term")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term")
    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency for a term")
    idf_parser.add_argument("term", type=str, help="Term")
    tfidf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF for a document and term")
    tfidf_parser.add_argument("doc_id", type=int, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Term")
    bm25_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF for a term")
    bm25_parser.add_argument("term", type=str, help="Term")
    bm25tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF for a document and term")
    bm25tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25tf_parser.add_argument("term", type=str, help="Term")
    bm25tf_parser.add_argument("--k1", type=float, nargs='?', default=BM25_K1, help="BM25 k1 parameter (default: 1.5)")
    bm25tf_parser.add_argument("--b", type=float, nargs='?', default=BM25_B, help="BM25 b parameter (default: 0.75)")
    bm25_search_parser = subparsers.add_parser("bm25search", help="Search movies using BM25")
    bm25_search_parser.add_argument("query", type=str, help="Search query")
    bm25_search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Limit number of results (default: 5)")

    args = parser.parse_args()
    index = InvertedIndex()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}\n")
            search_results = search_movies(args.query)
            for result in search_results:
                print(f"{result['id']}: {result['title']}")
        
        case "build":
            print("Building inverted index...")
            index.build()
            index.save()
            print("Inverted index built and saved.")

        case "tf":
            check_cache()
            index.load()
            tf = index.get_tf(args.doc_id, args.term)
            print(f"Term Frequency of '{args.term}' in document {args.doc_id}: {tf}")

        case "idf":
            check_cache()
            index.load()
            idf = index.get_idf(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")

        case "tfidf":
            check_cache()
            index.load()
            tf = index.get_tf(args.doc_id, args.term)
            idf = index.get_idf(args.term)
            tf_idf = tf * idf
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")
        
        case "bm25idf":
            check_cache()
            index.load()
            bm25_idf = index.get_bm25_idf(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25_idf:.2f}")

        case "bm25tf":
            check_cache()
            index.load()
            bm25_tf = index.get_bm25_tf(args.doc_id, args.term, k1=BM25_K1)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25_tf:.2f}")

        case "bm25search":
            check_cache()
            index.load()
            print(f"BM25 Searching for: {args.query}\n")
            search_results = index.bm25_search(args.query, limit=args.limit)
            for i, result in enumerate(search_results):
                print(f"{i+1}. ({result['document']['id']}) {result['document']['title']} - Score: {result['score']:.2f}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
