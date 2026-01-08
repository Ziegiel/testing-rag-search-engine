import mimetypes
import types

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types



load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)
    
def gemini(parts):
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=parts,
    )
    return response

def load_image(image_path: str):
    mime, _ = mimetypes.guess_type(image_path)
    mime = mime or "image/jpeg"

    with open(image_path, "rb") as f:
        image_data = f.read()
    
    return mime, image_data

def analyze_image(image_path: str, prompt: str):
    mime, image_data = load_image(image_path)
    
    system_prompt = f"""Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
    - Synthesize visual and textual information
    - Focus on movie-specific details (actors, scenes, style, etc.)
    - Return only the rewritten query, without any additional commentary
    """

    parts = [
            system_prompt,
            types.Part.from_bytes(data=image_data, mime_type=mime),
            prompt.strip(),
            ]

    response = gemini(parts)

    return response