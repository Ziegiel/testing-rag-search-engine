#!/usr/bin/env python3

import json
import math
import os
import re
import pickle
import string
from collections import Counter
from nltk.stem import PorterStemmer
from .search_utils import (
    DOCMAP_PATH,
    INDEX_PATH,
    BM25_K1, 
    BM25_B,
    CACHE_DIR,
    load_movies, 
    load_stopwords, 
    )

def tokenize(text):
    pattern = r"[{}]+".format(re.escape(string.punctuation))
    text = re.sub(pattern, "", text)
    tokens = text.lower().split()
    filtered_tokens = remove_stopwords(tokens)
    stemmed_tokens = stem_tokens(filtered_tokens)
    return stemmed_tokens

def remove_stopwords(tokens):
    stopwords = load_stopwords()
    filtered_tokens = [token for token in tokens if token not in stopwords]
    return filtered_tokens

def stem_tokens(tokens):
    stemmer = PorterStemmer()
    stemmed = [stemmer.stem(token) for token in tokens]
    return stemmed

def match_tokens(query, movie):
    query_tokens = tokenize(query)
    movie_tokens = tokenize(movie)
    return any(a in b for a in query_tokens for b in movie_tokens)


class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.docmap = {}
        self.term_frequency = {}
        self.doclengths = {}
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.tf_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")

    def __add_document(self, doc_id: str, text: str):
        tokens = tokenize(text)
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)
            if token not in self.term_frequency:
                self.term_frequency[token] = Counter()
            self.term_frequency[token][doc_id] += 1
        self.doclengths[doc_id] = len(tokens)

    def __get_avg_doc_length(self):
        total_length = sum(self.doclengths.values())
        return total_length / len(self.doclengths) if self.doclengths else 0

    def get_documents(self, term: str):
        return sorted(self.index.get(term.lower(), []))
    
    def get_tf(self, doc_id: str, term: str):
        tokenized_term = tokenize(term)
        if not tokenized_term or len(tokenized_term) > 1:
            raise Exception("Error: Term must be a single token after tokenization.")
        return self.term_frequency.get(tokenized_term[0], {}).get(doc_id, 0)
    
    def get_idf(self, term: str):
        tokenized_term = tokenize(term)
        if not tokenized_term or len(tokenized_term) > 1:
            raise Exception("Error: Term must be a single token after tokenization.")
        term = tokenized_term[0]
        total_doc_count = len(self.docmap)
        term_match_doc_count = len(self.index.get(term, []))
        idf = math.log((total_doc_count + 1) / (term_match_doc_count + 1))
        return idf
    
    def get_bm25_idf(self, term: str):
        tokenized_term = tokenize(term)
        if not tokenized_term or len(tokenized_term) > 1:
            raise Exception("Error: Term must be a single token after tokenization.")
        term = tokenized_term[0]
        total_doc_count = len(self.docmap)
        term_match_doc_count = len(self.index.get(term, []))
        idf = math.log((total_doc_count - term_match_doc_count + 0.5) / (term_match_doc_count + 0.5) + 1)
        return idf
    
    def get_bm25_tf(self, doc_id: str, term: str, k1: int = BM25_K1, b: float = BM25_B):
        tf = self.get_tf(doc_id, term)
        doc_length = self.doclengths.get(doc_id, 0)
        avg_doc_length = self.__get_avg_doc_length()
        norm_doc_length = (1 - b) + b * (doc_length / avg_doc_length) if avg_doc_length > 0 else 1
        bm25_tf = (tf * (k1 + 1)) / (tf + k1 * norm_doc_length) if tf > 0 else 0
        return bm25_tf
    
    def bm25(self, doc_id: str, term: str):
        bm25_idf = self.get_bm25_idf(term)
        bm25_tf = self.get_bm25_tf(doc_id, term)
        return bm25_idf * bm25_tf

    def bm25_search(self, query: str, limit: int):
        query_tokens = tokenize(query)
        scores = {}
        for query_token in query_tokens:
            matching_doc_ids = self.get_documents(query_token)
            for doc_id in matching_doc_ids:
                if doc_id not in scores:
                    scores[doc_id] = 0
                scores[doc_id] += self.bm25(doc_id, query_token)
        ranked_docs = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        results = []
        for doc, score in ranked_docs[:limit]:
            results.append({'document': self.docmap[doc], 'score': score})
        return results

    def build(self):
        movies = load_movies()
        for movie in movies:
            doc_id = movie["id"]
            text = f"{movie['title']} {movie['description']}"
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, text)
    
    def save(self):
        os.makedirs("cache", exist_ok=True)
        with open("cache/index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open("cache/docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
        with open("cache/term_frequency.pkl", "wb") as f:
            pickle.dump(self.term_frequency, f)
        with open("cache/doclengths.pkl", "wb") as f:
            pickle.dump(self.doclengths, f)
    
    def load(self):
        with open("cache/index.pkl", "rb") as f:
            self.index = pickle.load(f)
        with open("cache/docmap.pkl", "rb") as f:
            self.docmap = pickle.load(f)
        with open("cache/term_frequency.pkl", "rb") as f:
            self.term_frequency = pickle.load(f)
        with open("cache/doclengths.pkl", "rb") as f:
            self.doclengths = pickle.load(f)


def search_movies(query: str):
    index = InvertedIndex()
    if not (os.path.exists(INDEX_PATH) and os.path.exists(DOCMAP_PATH)):
        raise Exception("Error: Inverted index not found. Please build the index first using the 'build' command.")
    index.load()

    query_tokens = tokenize(query)
    seen, results = set(), []
    for query_token in query_tokens:
        matching_doc_ids = index.get_documents(query_token)
        for doc_id in matching_doc_ids:
            if doc_id not in seen:
                seen.add(doc_id)
                doc = index.docmap[doc_id]
                results.append(doc)
                if len(results) >= 5:
                    return results
    return results
