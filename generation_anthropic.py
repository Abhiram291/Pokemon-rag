"""
Generation step: takes the chunks that passed the citation gate, renders
the versioned prompt, and calls Claude to produce the final answer.

Requires ANTHROPIC_API_KEY to be set in your environment. Get one at
https://console.anthropic.com -- this script does not work without it,
and was NOT live-tested in the build environment (no API key available
there), so run ask.py yourself once you have a key to confirm it end to end.
"""

import os
import anthropic

from prompt_loader import render

MODEL = "claude-sonnet-4-6"  # swap for whichever current model you're using


def generate_answer(question: str, supporting_chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[Source: {c['id']} ({c['source']})]\n{c['text']}" for c in supporting_chunks
    )
    prompt = render("system_answer", context=context, question=question)

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model=MODEL,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text
