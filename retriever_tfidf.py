"""
Federated hybrid retriever: builds a SEPARATE BM25 + TF-IDF index per
document source (pokemon, move, item, type_efficacy, evolution, nature,
form, learnset, movelearn, held_item, historical_changes), retrieves a
bounded number of candidates from EACH source, then RRF-fuses everything
into one ranked list.

WHY THIS EXISTS: a first version used one flat index over the whole 81,692
doc corpus. It worked for move-learn questions but silently broke type
matchup and item questions, because movelearn_docs.jsonl is 90.8% of the
corpus -- any query mentioning a Pokemon's name matched thousands of
movelearn chunks by raw keyword overlap, crowding out the 18-document
type_efficacy collection entirely. Retrieving per-source with a bounded k
guarantees every source gets a fair shot regardless of its size, then RRF
decides final ranking on relevance, not on which source happens to be huge.

PRODUCTION NOTE: same TF-IDF-as-embedding-stand-in caveat as
hybrid_retriever.py -- swap in a real embedding model + per-source Chroma
collections (or metadata-filtered single collection) in your real environment.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from load_corpus import load_corpus


@dataclass
class SourceIndex:
    ids: list
    texts: list
    by_id: dict
    bm25: BM25Okapi
    vectorizer: TfidfVectorizer
    tfidf_matrix: object


@dataclass
class FederatedHybridRetriever:
    corpus: list[dict] = field(default_factory=list)
    per_source_k: int = 8  # candidates pulled from EACH source, EACH method (bm25/vector)

    def __post_init__(self):
        by_source = defaultdict(list)
        for d in self.corpus:
            by_source[d["source"]].append(d)

        self.indexes: dict[str, SourceIndex] = {}
        for source, docs in by_source.items():
            ids = [d["id"] for d in docs]
            texts = [d["text"] for d in docs]
            by_id = {d["id"]: d for d in docs}
            tokenized = [t.lower().split() for t in texts]
            bm25 = BM25Okapi(tokenized)
            vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
            tfidf_matrix = vectorizer.fit_transform(texts) if texts else None
            self.indexes[source] = SourceIndex(ids, texts, by_id, bm25, vectorizer, tfidf_matrix)

    def retrieve(self, query: str) -> list[dict]:
        """Pull per_source_k candidates from BM25 and vector search in EVERY
        source, then RRF-fuse the combined pool. No source can be shut out."""
        bm25_lists = []
        vec_lists = []

        for source, idx in self.indexes.items():
            bm25_scores = idx.bm25.get_scores(query.lower().split())
            top_bm25 = sorted(range(len(idx.texts)), key=lambda i: bm25_scores[i], reverse=True)[: self.per_source_k]
            bm25_lists.append([idx.ids[i] for i in top_bm25])

            if idx.tfidf_matrix is not None:
                query_vec = idx.vectorizer.transform([query])
                sims = cosine_similarity(query_vec, idx.tfidf_matrix)[0]
                top_vec = sorted(range(len(idx.texts)), key=lambda i: sims[i], reverse=True)[: self.per_source_k]
                vec_lists.append([idx.ids[i] for i in top_vec])

        return self._rrf_fuse(bm25_lists + vec_lists)

    def _rrf_fuse(self, ranked_lists: list[list[str]], k: int = 60) -> list[dict]:
        scores: dict[str, float] = {}
        for ranked in ranked_lists:
            for rank, doc_id in enumerate(ranked):
                scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)

        ranked_ids = sorted(scores, key=scores.get, reverse=True)
        by_id_all = {}
        for idx in self.indexes.values():
            by_id_all.update(idx.by_id)
        return [by_id_all[doc_id] for doc_id in ranked_ids]


if __name__ == "__main__":
    retriever = FederatedHybridRetriever(load_corpus())
    queries = [
        "what level does Pikachu learn Thunderbolt",
        "what is Charizard weak to",
        "what does Leftovers do",
        "how does Eevee evolve into Umbreon",
    ]
    for q in queries:
        print(f"\nQuery: {q}")
        for doc in retriever.retrieve(q)[:5]:
            print(f"  [{doc['source']}] {doc['id']}: {doc['text'][:100]}")
