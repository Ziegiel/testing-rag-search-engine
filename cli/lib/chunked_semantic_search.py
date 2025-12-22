from .semantic_search import (
    SemanticSearch, 
    semantic_chunk_text,
    cosine_similarity,

    )
from .search_utils import embedding_model_name, load_movies
import numpy as np
import json
import os

class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model: str = embedding_model_name):
        super().__init__(model)
        self.chunk_embeddings = None
        self.chunks_metadata = []

    def build_chunk_embeddings(self, documents):
        self.documents = documents
        for document in documents:
            self.document_map[document["id"]] = document

        
        all_chunks = []
        chunks_metadata = []
        for idx, document in enumerate(documents, start=0):
            if document['description'].strip() == "":
                continue
            chunks = semantic_chunk_text(document['description'], chunk_size=4, overlap=1)
            all_chunks.extend(chunks)
            for chunk_idx, chunk in enumerate(chunks, start=1):
                chunks_metadata.append({
                    "movie_idx": idx,
                    "chunk_idx": chunk_idx,
                    "total_chunks": len(chunks),
                })
        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunks_metadata = chunks_metadata
        np.save("cache/chunk_embeddings.npy", self.chunk_embeddings)
        with open("cache/chunk_metadata.json", "w") as f:
            json.dump({"chunks": self.chunks_metadata, "total_chunks": len(all_chunks)}, f, indent=2)
        return self.chunk_embeddings
    
    def load_or_create_chunk_embeddings(self, documents: list[dict]):
        if os.path.exists("cache/chunk_embeddings.npy") and os.path.exists("cache/chunk_metadata.json"):
            self.chunk_embeddings = np.load("cache/chunk_embeddings.npy")
            with open("cache/chunk_metadata.json", "r") as f:
                metadata = json.load(f)
                self.chunks_metadata = metadata["chunks"]
            self.documents = documents
            if len(self.chunk_embeddings) != len(self.chunks_metadata):
                print("Warning: Mismatch in number of chunk embeddings and metadata. Rebuilding chunk embeddings.")
                return self.build_chunk_embeddings(documents)
            for document in documents:
                self.document_map[document["id"]] = document
            return self.chunk_embeddings
        else:
            return self.build_chunk_embeddings(documents)
        
    def search_chunks(self, query: str, limit: int = 10):
        if self.chunk_embeddings is None or not self.chunks_metadata:
            raise Exception("Error: Chunk embeddings not loaded. Please load or create chunk embeddings first.")
        query_embedding = self.generate_embedding(query)
        chunk_scores = []
        for idx, chunk_embedding in enumerate(self.chunk_embeddings):
            sim = cosine_similarity(query_embedding, chunk_embedding)
            chunk_scores.append({
                "chunk_idx": idx,
                "movie_idx": self.chunks_metadata[idx]["movie_idx"],
                "score": sim, 
                })
        
        movie_index_scores = {}
        for chunk_score in chunk_scores:
            if chunk_score["movie_idx"] not in movie_index_scores:
                movie_index_scores[chunk_score["movie_idx"]] = 0
            if chunk_score["score"] > movie_index_scores[chunk_score["movie_idx"]]:
                movie_index_scores[chunk_score["movie_idx"]] = chunk_score["score"]
        ranked_movies = sorted(movie_index_scores.items(), key=lambda item: item[1], reverse=True)
        results = []
        for movie_idx, score in ranked_movies[:limit]:
            movie = self.documents[movie_idx]
            doc_id = movie["id"]
            title = movie["title"]
            document = movie["description"]
            metadata = self.chunks_metadata
            results.append({
                "id": doc_id,
                "title": title,
                "document": document[:100],
                "score": round(score, 4),
                "metadata": metadata or {}
                })
        
        return results
    
def embed_chunks():
    movies = load_movies()
    chunked_search = ChunkedSemanticSearch()
    return chunked_search.load_or_create_chunk_embeddings(movies)
    
def search_chunked(query: str, limit: int = 5):
    movies = load_movies()
    chunked_search = ChunkedSemanticSearch()
    chunked_search.load_or_create_chunk_embeddings(movies)
    return chunked_search.search_chunks(query, limit)