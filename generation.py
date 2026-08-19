"""
Generation step: takes the chunks that passed the citation gate, renders
the versioned prompt, and calls Gemini to produce the final answer.

Uses Google's Gemini API, which has a genuine free tier (no credit card,
~1,500 requests/day on Gemini Flash as of writing) -- unlike Anthropic's
API, which is pay-as-you-go from a $0 starting balance. See
generation_anthropic.py for the original Claude-based version, kept as a
reference/backup.

Requires GEMINI_API_KEY to be set in your environment. Get one free at
https://aistudio.google.com/apikey -- click "Create API key", no billing
setup required. The key will look like AIzaSy... (NOT the AQ.-prefixed
string from earlier in this conversation -- that was a different kind of
Google credential, not a Gemini API key; get a fresh one from the link
above specifically).

Not live-tested in the build environment (no key available there) -- run
this yourself once to confirm end to end.
"""

import os
from google import genai

from prompt_loader import render

MODEL = "gemini-3.5-flash-lite"  


def generate_answer(question: str, supporting_chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[Source: {c['id']} ({c['source']})]\n{c['text']}" for c in supporting_chunks
    )
    prompt = render("system_answer", context=context, question=question)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text
