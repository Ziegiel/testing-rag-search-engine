import os
import time
import json

from .test_gemini import rank_documents_individually, rank_documents_batch, evaluate_search_performance
from .search_utils import load_movies

from .keyword_search import InvertedIndex
from .chunked_semantic_search import ChunkedSemanticSearch
from sentence_transformers import CrossEncoder


class HybridSearch:
    def __init__(self, documents):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query, limit):
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query, alpha, limit=5):
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)
        
        bm25_scores = [r["score"] for r in bm25_results]
        sem_scores = [r["score"] for r in semantic_results]
        
        bm25_normalized = normalize_scores(bm25_scores) 
        sem_normalized = normalize_scores(sem_scores)

        combined_results = {}

        for i in range(len(bm25_results)):
            bm25_results[i]['score'] = bm25_normalized[i]            
            combined_results[bm25_results[i]['document']['title']] = [bm25_results[i], None]
            
        for i in range(len(semantic_results)):
            semantic_results[i]['score'] = sem_normalized[i]
            if semantic_results[i]['title'] in combined_results:
                combined_results[semantic_results[i]['title']][1] = semantic_results[i]
            else:
                combined_results[semantic_results[i]['title']] = [None, semantic_results[i]]

        combined_scores = []

        for title, (bm25_res, sem_res) in combined_results.items():
            if bm25_res is None:
                bm25_res = {'score': 0}
                description = sem_res['document'][:100] if sem_res else ""
            elif sem_res is None:
                sem_res = {'score': 0}
                description = bm25_res['document']['description'][:100] if bm25_res else ""
            else:
                description = bm25_res['document']['description'][:100]
            bm25_score = bm25_res['score']
            sem_score = sem_res['score']
            hybrid_score = alpha * bm25_score + (1 - alpha) * sem_score

            combined_scores.append({
                "hybrid_score": hybrid_score,
                "BM25_score": bm25_score,
                "semantic_score": sem_score,
                "title": title,
                "description": description + "...",
                })
        combined_scores.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return combined_scores[:limit]
        

    def rrf_search(self, query, k=60, limit=10):
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        bm25_rankings = {res['document']['id']: [rrf_score(rank + 1, k), rank + 1, None, res['document']['description'], res['document']['title']] for rank, res in enumerate(bm25_results)}
        sem_rankings = {res['id']: [rrf_score(rank + 1, k), None, rank + 1, res['document'], res['title']] for rank, res in enumerate(semantic_results)}

        combined_results = {}
        for doc_id, (score, rank_bm25, rank_sem, description, title) in bm25_rankings.items():
            combined_results[doc_id] = [score, rank_bm25, rank_sem, description, title]
        for doc_id, (score, rank_bm25, rank_sem, description, title) in sem_rankings.items():
            if doc_id in combined_results:
                combined_results[doc_id][0] += score
                combined_results[doc_id][2] = rank_sem
            else:
                combined_results[doc_id] = [score, rank_bm25, rank_sem, description, title]

        final_scores = []
        for doc_id, (combined_score, rank_bm25, rank_sem, description, title) in combined_results.items():
            final_scores.append({
                "rrf_score": combined_score,
                "BM25_rank": rank_bm25,
                "semantic_rank": rank_sem,
                "title": title,
                "description": description[:100] + "...",
                "document": description,
                "id": doc_id
                })
            
        final_scores.sort(key=lambda x: x["rrf_score"], reverse=True)

        return final_scores[:limit]

def rrf_score(rank, k=60):
    return 1 / (k + rank)
    
def normalize_scores(scores):
    min_score = min(scores)
    max_score = max(scores)
    if max_score - min_score == 0:
        return [1.0 for _ in scores]
    return [(score - min_score) / (max_score - min_score) for score in scores]

def hybrid_search(query: str, alpha: float = 0.5, limit: int = 5):
    movies = load_movies()
    hybrid_search_instance = HybridSearch(movies)
    results = hybrid_search_instance.weighted_search(query, alpha, limit)
    for idx, result in enumerate(results, start=1):
        print(f"{idx}. {result['title']}\n(Hybrid Score: {result['hybrid_score']:.4f},",
              f"\nBM25 Score: {result['BM25_score']:.4f}, Semantic Score: {result['semantic_score']:.4f})",
              f"\nDescription: {result['description']}\n")

def rrf_hybrid_search(query: str, k: int = 60, limit: int = 5, supress_output: bool = False):
    movies = load_movies()
    hybrid_search_instance = HybridSearch(movies)
    results = hybrid_search_instance.rrf_search(query, k, limit)
    if not supress_output:
        for idx, result in enumerate(results, start=1):
            print(f"{idx}. {result['title']}\n(RRF Score: {result['rrf_score']:.4f},",
                f"\nBM25 Rank: {result['BM25_rank']}, Semantic Rank: {result['semantic_rank']})",
                f"\nDescription: {result['description']}\n")
    return results

def rerank_results(results, query: str, method: str, limit: int = 5, supress_output: bool = False):
    if method == "individual":
        # sleep flag to avoid rate limits
        rate_limit = 75
        counter = 0
        for result in results:
            score = rank_documents_individually(result, query)
            result['rerank_score'] = score
            counter += 1
            if counter % 5 == 0:
                time.sleep(rate_limit)
            time.sleep(3)  # brief pause between requests
        results.sort(key=lambda x: x['rerank_score'], reverse=True)

        if not supress_output:
            for idx, result in enumerate(results[:limit], start=1):
                print(f"{idx}. {result['title']}\n(Rerank Score: {result.get('rerank_score', 'N/A')})",
                    f"\nDescription: {result['description']}\n")
        return results
    
    if method == "batch":
        movies_list_str = ""
        for result in results:
            movies_list_str += f"{result.get('id', '')}: {result.get('title', '')} - {result.get('document', '')}\n"
        ranked_ids_json = rank_documents_batch(movies_list_str, query)
        ranked_ids = json.loads(ranked_ids_json)
        sorted_results = sorted(results, key=lambda x: ranked_ids.index(x.get('id')) if x.get('id') in ranked_ids else float('inf'))
 
        if not supress_output:
            for idx, result in enumerate(sorted_results[:limit], start=1):
                print(f"{idx}. {result['title']}\n(RRF Score: {result['rrf_score']:.4f},",
                    f"\nBM25 Rank: {result['BM25_rank']}, Semantic Rank: {result['semantic_rank']})",
                    f"\nDescription: {result['description']}\n")
        return sorted_results
    
    if method == "cross-encoder":
        pairs_list = []
        for result in results:
            pairs_list.append([query, f"{result.get('title', '')} - {result.get('document', '')}"])
        if not supress_output:
            print(f"Reranking top {limit} results using Cross-Encoder method:\n")
        cross_encoder = CrossEncoder('cross-encoder/ms-marco-TinyBERT-L2-v2')
        scores = cross_encoder.predict(pairs_list)

        sorted_results = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)

        if not supress_output:
            for idx, (result, score) in enumerate(sorted_results[:limit], start=1):
                print(f"{idx}. {result['title']}\nCross-Encoder Score: {score:.4f} \nRRF Score: {result['rrf_score']:.4f}",
                    f"\nBM25 Rank: {result['BM25_rank']}, Semantic Rank: {result['semantic_rank']}",
                    f"\nDescription: {result['description']}\n")
        return [res for res, score in sorted_results[:limit]]
    
        
def evaluate(query: str, results):
    formatted_results = ""
    for result in results:
        formatted_results += f"{result['title']} - {result['document']}\n"
    evaluation_json = evaluate_search_performance(query, formatted_results)
    evaluation = json.loads(evaluation_json)

    for idx, item in enumerate(zip(evaluation, results), start=1):
        score, result = item
        print(f"{idx}. {result['title']}: {score}/3")
    
    return zip(evaluation, results)

