"""
Reranker + citation gate.

PRODUCTION NOTE: a real cross-encoder (e.g. sentence-transformers'
cross-encoder/ms-marco-MiniLM-L-6-v2) jointly encodes (query, candidate)
pairs and outputs a learned relevance score -- much stronger than this. That
model lives on Hugging Face, which this sandbox can't reach. This reranker
is a lexical stand-in: term-overlap ratio + TF-IDF cosine similarity,
computed PER CANDIDATE against the query directly (unlike the retriever's
per-source TF-IDF, this compares query to just the 40-80 candidates on hand,
which is what a cross-encoder does too -- score candidates directly against
the query, not against a whole collection).

The citation gate logic (decline if nothing scores above threshold) is
architecturally real regardless of which scoring function sits above it --
that's the actual point being demonstrated here.
"""

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in ENGLISH_STOP_WORDS}


@dataclass
class Reranker:
    top_n: int = 5

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        if not candidates:
            return []

        query_tokens = _tokens(query)
        texts = [c["text"] for c in candidates]

        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            matrix = vectorizer.fit_transform([query] + texts)
            query_vec, doc_vecs = matrix[0:1], matrix[1:]
            cos_sims = cosine_similarity(query_vec, doc_vecs)[0]
        except ValueError:
            cos_sims = [0.0] * len(candidates)

        for c, cos_sim in zip(candidates, cos_sims):
            doc_tokens = _tokens(c["text"])
            overlap = len(query_tokens & doc_tokens) / max(len(query_tokens), 1)
            # Weighted blend: exact term overlap matters more than cosine here,
            # since a real cross-encoder would key heavily on exact entity/attribute matches
            c["rerank_score"] = round(0.65 * overlap + 0.35 * float(cos_sim), 4)

        ranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        return ranked[: self.top_n]


def citation_gate(reranked: list[dict], threshold: float = 0.4) -> dict:
    if not reranked or reranked[0]["rerank_score"] < threshold:
        return {
            "decision": "decline",
            "message": "I don't have enough evidence in the source documents to answer this.",
            "top_score": reranked[0]["rerank_score"] if reranked else 0.0,
        }
    return {"decision": "answer", "supporting_chunks": reranked, "top_score": reranked[0]["rerank_score"]}


if __name__ == "__main__":
    from retriever import FederatedHybridRetriever
    from load_corpus import load_corpus

    retriever = FederatedHybridRetriever(load_corpus())
    reranker = Reranker(top_n=5)

    queries = [
        "what level does Pikachu learn Thunderbolt",
        "what is Charizard weak to",
        "what does Leftovers do",
        "how does Eevee evolve into Umbreon",
        "what is the best Pokemon for gen 9 OU tier",  # should trigger decline
    ]

    for q in queries:
        candidates = retriever.retrieve(q)
        reranked = reranker.rerank(q, candidates)
        gate_result = citation_gate(reranked)

        print(f"\nQuery: {q}")
        print(f"Gate decision: {gate_result['decision']} (top score: {gate_result['top_score']})")
        if gate_result["decision"] == "answer":
            for c in reranked[:3]:
                print(f"  score={c['rerank_score']:.3f} [{c['source']}] {c['text'][:90]}")
        else:
            print(f"  -> {gate_result['message']}")
