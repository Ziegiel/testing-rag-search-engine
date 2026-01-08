import argparse
import json
from lib.hybrid_search import rrf_hybrid_search
from lib.search_utils import GOLDEN_DATASET_PATH



def main():
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    # run evaluation logic here
    with open(GOLDEN_DATASET_PATH, "r") as f:
        golden_data = json.load(f)
    
    print (f"k={limit}\n")

    for test in golden_data["test_cases"]:
        results = rrf_hybrid_search(test["query"], k=60, limit=limit, supress_output=True)
        retrived_movies = [result["title"].lower() for result in results]
        relevant_movies = [title.lower() for title in test["relevant_docs"]]
        true_positives = set(retrived_movies).intersection(set(relevant_movies))
        precision = len(true_positives) / len(retrived_movies) if retrived_movies else 0
        recall = len(true_positives) / len(relevant_movies) if relevant_movies else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        print(
            f"Query: {test['query']}",
            f"\nPrecision@{limit}: {precision:.4f}",
            f"\nRecall@{limit}: {recall:.4f}",
            f"\nF1 Score: {f1_score:.4f}",
            f"\nRetrieved: {retrived_movies}",
            f"\nRelevant: {relevant_movies}",
            "\n", "-"*80,
            "\n"
            ) 


if __name__ == "__main__":
    main()