import argparse

from lib.augmented_generation import rag, summarize, citations, question_answer

def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summerize_parser = subparsers.add_parser(
        "summarize", help="Summarize text using Gemini"
    )
    summerize_parser.add_argument("query", type=str, help="Text to summarize")
    summerize_parser.add_argument("--limit", type=int, default=5, help="Number of documents to retrieve for RAG")

    citation_parser = subparsers.add_parser(
        "citations", help="Cite sources for a given query"
    )
    citation_parser.add_argument("query", type=str, help="Query to cite sources for")
    citation_parser.add_argument("--limit", type=int, default=5, help="Number of documents to retrieve for citations")

    question_parser = subparsers.add_parser(
        "question", help="Answer a question using Gemini"
    )
    question_parser.add_argument("query", type=str, help="Question to answer")
    question_parser.add_argument("--limit", type=int, default=5, help="Number of documents to retrieve for answering the question")

    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query

            results = rag(query)

            print("search results:")
            for res in results["search_results"]:
                print(f"\t- {res['title']}")
            print("\nRAG Response:")
            print(results["answer"])

        case "summarize":
            query = args.query
            limit = args.limit
            summary = summarize(query, limit=limit)

            print("Search results:")
            for res in summary["search_results"]:
                print(f"\t- {res['title']}")
            print("\nSummary:")
            print(summary["summary"])

        case "citations":
            query = args.query
            limit = args.limit
            citation_results = citations(query, limit=limit)
            
            print("Search results:")
            for res in citation_results["search_results"]:
                print(f"\t- {res['title']}")
            print("\nCitations Summary:")
            print(citation_results["answer"])

        case "question":
            query = args.query
            limit = args.limit
            answer_results = question_answer(query, limit=limit)

            print("Search results:")
            for res in answer_results["search_results"]:
                print(f"\t- {res['title']}")
            print("\nAnswer:")
            print(answer_results["answer"])
            

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
