from .test_gemini import gemini_api
from .hybrid_search import HybridSearch
from .search_utils import DEFAULT_SEARCH_LIMIT, RRF_K, SEARCH_MULTIPLIER, load_movies

def get_documents(query: str, limit: int = DEFAULT_SEARCH_LIMIT):
    movies = load_movies()
    hybrid_search = HybridSearch(movies)
    search_results = hybrid_search.rrf_search(
        query, k=RRF_K, limit=limit
    )

    if not search_results:
        return {
            "query": query,
            "search_results": [],
            "error": "No results found",
        }

    return {
        "query": query,
        "search_results": search_results,
    }

def generate_context(search_results, limit: int = DEFAULT_SEARCH_LIMIT):
    context = ""

    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"

    return context

def generate_answer(query: str, search_results, limit: int = DEFAULT_SEARCH_LIMIT):
    context = ""

    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""Answer the question or provide information based on the provided documents. This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Query: {query}

Documents:
{context}

Provide a comprehensive answer that addresses the query:"""

    response = gemini_api(prompt)
    return (response.text or "").strip()

def rag(query, limit=DEFAULT_SEARCH_LIMIT):
    results = get_documents(query, limit=limit)
    search_results = results["search_results"]

    answer = generate_answer(query, search_results, limit)

    return {
        "query": query,
        "search_results": search_results[:limit],
        "answer": answer,
    }

def summarize(query: str, limit: int = DEFAULT_SEARCH_LIMIT):
    results = get_documents(query, limit=limit)
    search_results = results["search_results"]
    context = generate_context(search_results, limit=limit)

    prompt = f"""
Provide information useful to this query by synthesizing information from multiple search results in detail.
The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
This should be tailored to Hoopla users. Hoopla is a movie streaming service.
Query: {query}
Search Results:
{context}
Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
"""
    response = gemini_api(prompt)
    summery = (response.text or "").strip()

    return {
        "query": query,
        "search_results": search_results,
        "summary": summery,
    }

def citations(query: str, limit: int = DEFAULT_SEARCH_LIMIT):
    results = get_documents(query, limit=limit)
    search_results = results["search_results"]
    context = generate_context(search_results, limit=limit)

    prompt = prompt = f"""Answer the question or provide information based on the provided documents.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

Query: {query}

Documents:
{context}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources using [1], [2], etc. format when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the documents, say "I don't have enough information"
- Be direct and informative

Answer:"""
    
    response = gemini_api(prompt)
    answer_with_citations = (response.text or "").strip()
    return {
        "query": query,
        "search_results": search_results,
        "answer": answer_with_citations,
    }

def question_answer(query: str, limit: int = DEFAULT_SEARCH_LIMIT):
    results = get_documents(query, limit=limit)
    search_results = results["search_results"]
    context = generate_context(search_results, limit=limit)

    prompt = prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Question: {query}

Documents:
{context}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""

    response = gemini_api(prompt)
    answer = (response.text or "").strip()
    return {
        "query": query,
        "search_results": search_results,
        "answer": answer,
    }