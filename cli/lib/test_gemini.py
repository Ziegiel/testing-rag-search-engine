import os
import time
from dotenv import load_dotenv
from google import genai

from .search_utils import AI_MODEL_NAME, GEMMA_MODEL_NAME
from google.genai.errors import ServerError

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")
# print(f"Using key {api_key[:6]}...")

client = genai.Client(api_key=api_key)
    
def gemini_api(prompt: str):
    response = client.models.generate_content(
        # model=AI_MODEL_NAME,
        # model=GEMMA_MODEL_NAME,
        model="gemini-2.5-flash-lite",
        contents=prompt
    )
    return response

def gemini_fix_spelling(query: str) -> str:
    prompt = f"""Fix any spelling errors in this movie search query.

Only correct obvious typos. Don't change correctly spelled words.

Query: "{query}"

If no errors, return the original query.
Corrected:"""

    response = gemini_api(prompt)
    corrected_query = response.text.strip().lower()
    print(f"Enhanced query (spell): '{query}' -> '{corrected_query}'\n")
    return corrected_query

def gemini_rewrite_query(query: str) -> str:
    prompt = f"""Rewrite this movie search query to be more specific and searchable.

Original: "{query}"

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep it concise (under 10 words)
- It should be a google style search query that's very specific
- Don't use boolean logic

Examples:

- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

Rewritten query:"""
    
    response = gemini_api(prompt)
    rewritten_query = response.text.strip().lower()
    print(f"Enhanced query (rewrite): '{query}' -> '{rewritten_query}'\n")
    return rewritten_query

def gemini_expand_query(query: str) -> str:
    prompt = f"""Expand this movie search query with related terms.

Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
This will be appended to the original query.

Examples:

- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
- "action movie with bear" -> "action thriller bear chase fight adventure"
- "comedy with bear" -> "comedy funny bear humor lighthearted"

Query: "{query}"
"""
    response = gemini_api(prompt)
    expanded_query = response.text.strip().lower()
    print(f"Enhanced query (expand): '{query}' -> '{expanded_query}'\n")

    return expanded_query

def rank_documents_individually(movie, query, max_retries=3):

    prompt = f"""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {movie.get("title", "")} - {movie.get("document", "")}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Give me ONLY the number in your response, no other text or explanation.

Score:"""
    
    for attempt in range(max_retries):
        try: 
            response = gemini_api(prompt)
            return response.text
        except ServerError as e:
            # only retry on 503
            if "503" not in str(e):
                raise
            wait = 10 * (attempt + 1)  # 10s, 20s, 30s...
            time.sleep(wait)
    # last attempt
    raise Exception("Max retries reached")

def rank_documents_batch(movies_list_str, query):
    prompt = f"""Rank these movies by relevance to the search query.

Query: "{query}"

Movies:
{movies_list_str}

Return ONLY the IDs in order of relevance (best match first). Return a valid JSON list, nothing else. For example:

[75, 12, 34, 2, 1]
"""
    response = gemini_api(prompt)
    ranked_ids = (response.text or "").strip()

    # Debug: print what we actually got
    print("Raw LLM response:")
    print(repr(ranked_ids))
    print("---")

    return ranked_ids

def evaluate_search_performance(query, formatted_results):
    prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{chr(10).join(formatted_results)}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers out than 0, 1, 2, or 3.

Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

[2, 0, 3, 2, 0, 1]"""
    
    response = gemini_api(prompt)
    evaluation = (response.text or "").strip()
    return evaluation


if __name__ == "__main__":
    prompt = "Why is Boot.dev such a great place to learn about RAG? Use one paragraph maximum."
    response = gemini_api(prompt)
    print("Response from Gemini API:")
    print(response.text)
    print("Prompt Tokens: ", response.usage_metadata.prompt_token_count,
          "\nResponse Tokens: ", response.usage_metadata.candidates_token_count)

