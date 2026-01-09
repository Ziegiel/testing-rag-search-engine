from PIL import Image
from sentence_transformers import SentenceTransformer
from .semantic_search import cosine_similarity
from .search_utils import load_movies

class MultiModalSearch():
    def __init__(self, docs ,model_name='clip-ViT-B-32'):
        self.model = SentenceTransformer(model_name)
        self.docs = docs
        texts = []
        for doc in docs:
            texts.append(f"{doc['title']}: {doc['description']}")
        self.texts = texts
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True)

    def embed_image(self, image_path):
        image = Image.open(image_path)
        image_embedding = self.model.encode([image])
        return image_embedding[0]
    
    def search_with_image(self, image_path):
        image_embedding = self.embed_image(image_path)
        similarities = []
        for idx, text_embedding in enumerate(self.text_embeddings):
            sim = float(cosine_similarity(image_embedding, text_embedding))
            similarities.append((sim, self.docs[idx]))
        sorted_similarities = sorted(similarities, key=lambda x: x[0], reverse=True)
        results = []
        for sim, doc in sorted_similarities[:5]:
            results.append({
                "similarity": sim,
                "title": doc["title"],
                "content": doc["description"],
                "id": doc["id"]
            })
        return results
        
    
def verify_image_embedding(image_path):
    search = MultiModalSearch()
    embedding = search.embed_image(image_path)
    return embedding


def image_search_command(image_path):
    movies = load_movies()
    search = MultiModalSearch(movies)
    search_results = search.search_with_image(image_path)
    return search_results