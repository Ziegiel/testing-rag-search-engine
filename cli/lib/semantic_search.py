import os
import re
from .search_utils import MOVIE_EMBEDDINGS_PATH, embedding_model_name, load_movies
from sentence_transformers import SentenceTransformer
import numpy as np


class SemanticSearch:
    def __init__(self, model: str = embedding_model_name):
        self.model = SentenceTransformer(model)
        self.index = self._load_index()
        self.embeddings = None
        self.documents = None
        self.document_map = {}

    def _load_index(self):
        # Placeholder for loading a semantic search index
        return {}

    def add_document(self, doc_id: str, content: str):
        # Placeholder for adding a document to the index
        self.index[doc_id] = content
    
    def generate_embedding(self, text: str):
        if not text:
            raise ValueError("Error: Input text for embedding generation cannot be empty.")
        embedding = self.model.encode([text])
        return embedding[0]
    
    def build_embeddings(self, documents):
        self.documents = documents
        content_list = []
        for document in documents:
            self.document_map[document["id"]] = document
            content_list.append(f"{document['title']}: {document['description']}")
        self.embeddings = self.model.encode(content_list, show_progress_bar=True)
        np.save(MOVIE_EMBEDDINGS_PATH, self.embeddings)
        return self.embeddings
    
    def load_or_create_embeddings(self, documents):
        if os.path.exists(MOVIE_EMBEDDINGS_PATH):
            self.embeddings = np.load(MOVIE_EMBEDDINGS_PATH)
            self.documents = documents
            if len(self.embeddings) != len(documents):
                print("Warning: Mismatch in number of embeddings and documents. Rebuilding embeddings.")
                return self.build_embeddings(documents)
            for document in documents:
                self.document_map[document["id"]] = document
            return self.embeddings
        else:
            return self.build_embeddings(documents)
        
    def search(self, query: str, limit: int = 5):
        if self.embeddings is None or self.documents is None:
            raise Exception("Error: Embeddings not loaded. Please load or create embeddings first.")
        query_embedding = self.generate_embedding(query)
        similarities = []
        for idx, doc_embedding in enumerate(self.embeddings):
            sim = cosine_similarity(query_embedding, doc_embedding)
            similarities.append((sim, self.documents[idx]))
        similarities.sort(key=lambda x: x[0], reverse=True)
        results = []
        for sim, doc in similarities[:limit]:
            results.append({
                'score': sim, 
                'title': doc['title'], 
                'description': doc['description']
                })
        return results
    
def verify_model():
    search_instance = SemanticSearch()
    model = search_instance.model
    print(f"Model loaded: {model}")
    print(f"Max sequence length: {model.max_seq_length}")

def embed_text(text: str):
    search_instance = SemanticSearch()
    embedding = search_instance.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings():
    search_instance = SemanticSearch()
    movies = load_movies()
    embeddings = search_instance.load_or_create_embeddings(movies)
    print(f"Number of docs:   {len(movies)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")

def embed_query_text(query: str):
    search_instance = SemanticSearch()
    embedding = search_instance.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0.0
    return dot_product / (norm_vec1 * norm_vec2)

def search_movies(query: str, limit: int = 5):
    search_instance = SemanticSearch()
    movies = load_movies()
    search_instance.load_or_create_embeddings(movies)
    results = search_instance.search(query, limit)
    for idx, result in enumerate(results, start=1):
        print(f"({idx}). {result['title']} (Score: {result['score']:.4f})",
              f"\n{result['description']}\n")
        
def chunk_text(text: str, chunk_size: int = 200, overlap: int = 20):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = ' '.join(words[max(i - overlap, 0):i + chunk_size])
        chunks.append(chunk)
    print(f"Chunking {len(text)} characters")
    for idx, chunk in enumerate(chunks, start=1):
        print(f"{idx}. {chunk}")

def semantic_chunk_text(text: str, chunk_size: int = 4, overlap: int = 0):
    text = text.strip()
    if not text:
        return []
    sentences = re.split(r'(?<=[.!?])\s+', text)

    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) == 1 and not text.endswith((".", "!", "?")):
        sentences = [text]

    chunks = []
    for i in range(0, len(sentences), chunk_size - overlap):
        chunk = sentences[i : min(i + chunk_size, len(sentences))]
        if chunks and len(chunk) <= overlap:
            break
        chunks.append(' '.join(chunk))
    return chunks
    