"""
Runs the full pipeline for one question: hybrid retrieval -> rerank ->
citation gate -> generation (or decline).

Usage:
    python ask.py "what level does Pikachu learn Thunderbolt"

Requires GEMINI_API_KEY in your environment for the generation step.
Retrieval + reranking + the citation gate work without any API key --
those run entirely locally, so you can test the pipeline up through the
gate decision even before wiring up an LLM key.
"""

import sys

from load_corpus import load_corpus
from retriever import FederatedHybridRetriever
from reranker import Reranker, citation_gate


def answer(question: str, retriever: FederatedHybridRetriever, reranker: Reranker) -> None:
    candidates = retriever.retrieve(question)
    reranked = reranker.rerank(question, candidates)
    gate_result = citation_gate(reranked)

    print(f"\nQuestion: {question}")
    print(f"Citation gate: {gate_result['decision']} (top relevance score: {gate_result['top_score']:.3f})")

    if gate_result["decision"] == "decline":
        print(f"-> {gate_result['message']}")
        return

    print("Supporting chunks:")
    for c in gate_result["supporting_chunks"]:
        print(f"  [{c['source']}] {c['id']} (score={c['rerank_score']:.3f})")

    try:
        from generation import generate_answer
        answer_text = generate_answer(question, gate_result["supporting_chunks"])
        print(f"\nAnswer:\n{answer_text}")
    except Exception as e:
        print(f"\n(Generation step not run: {e})")
        print("Set GEMINI_API_KEY to enable the generation step.")


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])

    print("Loading corpus and building indexes...")
    corpus = load_corpus()
    retriever = FederatedHybridRetriever(corpus)
    reranker = Reranker(top_n=5)

    answer(question, retriever, reranker)


if __name__ == "__main__":
    main()
