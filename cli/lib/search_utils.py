#!/usr/bin/env python3
import json
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")
STOPWORD_PATH = os.path.join(PROJECT_ROOT, "data", "stopwords.txt")
BM25_K1 = 1.5
BM25_B = 0.75

embedding_model_name = "all-MiniLM-L6-v2"

def load_movies():
    with open(DATA_PATH, "r") as f:
        movies_json = json.load(f)
    return movies_json["movies"]

def load_stopwords():
    with open(STOPWORD_PATH, "r") as f:
        stopwords = f.read().splitlines()
    return set(stopwords)