import os
import json
from google import genai
from google.genai import types

# If this model name stops working, set GEMINI_MODEL to a current one from AI Studio.
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")


def make_client(api_key: str):
    # A fresh client per request, so no key is ever kept between requests
    return genai.Client(api_key=api_key)


def ask_json(prompt: str, api_key: str):
    client = make_client(api_key)
    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    return json.loads(resp.text)


def check_key(api_key: str):
    # Listing models is a cheap way to confirm the key works
    client = make_client(api_key)
    for _ in client.models.list():
        break
