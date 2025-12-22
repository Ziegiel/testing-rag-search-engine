#!/usr/bin/env python3

import argparse
from lib.semantic_search import (
    embed_text,
    semantic_chunk_text, 
    verify_model, 
    verify_embeddings, 
    embed_query_text,
    search_movies,
    chunk_text
    )

from lib.chunked_semantic_search import (
    embed_chunks,
    search_chunked
    )


def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    verify_parser = subparsers.add_parser("verify", help="Verify semantic search model loading")
    embed_parser = subparsers.add_parser("embed_text", help="Generate embedding for input text")
    embed_parser.add_argument("text", type=str, help="Input text to generate embedding for")
    verify_embeddings_parser = subparsers.add_parser("verify_embeddings", help="Verify embedding generation for movie dataset")
    embedquery_parser = subparsers.add_parser("embedquery", help="Generate embedding for a query text")
    embedquery_parser.add_argument("query", type=str, help="Input query text to generate embedding for")
    search_parser = subparsers.add_parser("search", help="Search for similar documents")
    search_parser.add_argument("query", type=str, help="Input query text to search for")
    search_parser.add_argument("--limit", type=int, default=5, help="Number of top results to return")      
    chunk_parser = subparsers.add_parser("chunk", help="Chunk a large text document")
    chunk_parser.add_argument("text", type=str, help="Input text document to chunk")
    chunk_parser.add_argument("--chunk-size", type=int, default=200, help="Size of each chunk")
    chunk_parser.add_argument("--overlap", type=int, default=20, help="Overlap size between chunks")
    sematic_chunk_parser = subparsers.add_parser("semantic_chunk", help="Chunk a large text document semantically")
    sematic_chunk_parser.add_argument("text", type=str, help="Input text document to chunk semantically")
    sematic_chunk_parser.add_argument("--max-chunk-size", type=int, default=4, help="Size of each semantic chunk")
    sematic_chunk_parser.add_argument("--overlap", type=int, default=0, help="Overlap size between semantic chunks")
    embed_chunks_parser = subparsers.add_parser("embed_chunks", help="Embed chunks of movie descriptions")
    search_chunked_parser = subparsers.add_parser("search_chunked", help="Search chunked movie descriptions")
    search_chunked_parser.add_argument("query", type=str, help="Input query text to search for")
    search_chunked_parser.add_argument("--limit", type=int, default=5, help="Number of top results to return")

    args = parser.parse_args()

    match args.command:

        case "verify":
            verify_model()

        case "embed_text":
            embed_text(args.text)
        
        case "verify_embeddings":
            verify_embeddings()

        case "embedquery":
            embed_query_text(args.query)

        case "search":
            search_movies(args.query, args.limit)

        case "chunk":
            chunk_text(args.text, args.chunk_size, args.overlap)

        case "semantic_chunk":
            chunks = semantic_chunk_text(args.text, args.max_chunk_size, args.overlap)
            print(f"Semantically chunking {len(args.text)} characters")
            for idx, chunk in enumerate(chunks, start=1):
                print(f"{idx}. {chunk}")
        
        case "embed_chunks":
            embeddings = embed_chunks()
            print(f"Generated {len(embeddings)} chunked embeddings")

        case "search_chunked":
            results = search_chunked(args.query, args.limit)
            for idx, result in enumerate(results, start=1):
                print(f"({idx}). {result['title']} (Score: {result['score']:.4f})",
                      f"\n{result['document']}\n")

        case _:
            parser.print_help()
    

if __name__ == "__main__":
    main()