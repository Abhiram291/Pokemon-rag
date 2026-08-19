"""
Federated hybrid retriever: builds a SEPARATE BM25 + vector index per
document source (pokemon, move, item, type_efficacy, evolution, nature,
form, learnset, held_item, historical_changes), retrieves a bounded number
of candidates from EACH source, then RRF-fuses everything into one ranked
list.

WHY PER-SOURCE, NOT ONE FLAT INDEX: an earlier version used a single index
over the whole corpus. Large sources (item_docs: 2,223 docs) crowded out
small-but-important ones (type_efficacy_docs: only 18 docs) whenever a
query shared keywords with the big source. Retrieving per-source with a
bounded k guarantees every source gets a fair shot, then RRF decides final
ranking on relevance -- not on which source happens to be huge.

THIS VERSION vs. the TF-IDF version: same interface (FederatedHybridRetriever,
per_source_k, retrieve()) and identical BM25/RRF logic. The only change is
the vector-search half: real sentence-transformer embeddings via Chroma
instead of scikit-learn TF-IDF. TF-IDF is lexical (keyword overlap); this
is semantic (meaning-based), so queries like "what is Charizard weak to"
can match a Fire-type-efficacy chunk that never says the word "Charizard"
at all.

SETUP: `pip install sentence-transformers chromadb` (already in
requirements.txt). First run downloads the ~90MB all-MiniLM-L6-v2 model
from Hugging Face -- needs a normal internet connection, just not one this
build environment had. Embeddings are computed once and persisted to
./chroma_db/, so subsequent runs are fast; re-running only re-embeds
documents whose id/text actually changed (upsert, not re-add-everything),
which is also what makes the refresh pipeline from earlier practical.

NOT LIVE-TESTED in this build session for the same Hugging-Face-access
reason noted in the README -- the BM25 half and the RRF fusion logic are
identical to the already-tested TF-IDF version, so only the embedding
half is unverified here. Run the __main__ block below on your machine to
confirm before relying on it.
"""

from collections import defaultdict
from dataclasses import dataclass, field

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

from load_corpus import load_corpus

EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # small, fast, good enough for short factual chunks
CHROMA_PERSIST_DIR = "./chroma_db"


@dataclass
class SourceIndex:
    ids: list
    texts: list
    by_id: dict
    bm25: BM25Okapi
    collection: object  # chromadb Collection for this source


@dataclass
class FederatedHybridRetriever:
    corpus: list[dict] = field(default_factory=list)
    per_source_k: int = 8  # candidates pulled from EACH source, EACH method (bm25/vector)

    def __post_init__(self):
        by_source = defaultdict(list)
        for d in self.corpus:
            by_source[d["source"]].append(d)

        embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR, settings=Settings(anonymized_telemetry=False)
        )

        self.indexes: dict[str, SourceIndex] = {}
        for source, docs in by_source.items():
            ids = [d["id"] for d in docs]
            texts = [d["text"] for d in docs]
            by_id = {d["id"]: d for d in docs}

            tokenized = [t.lower().split() for t in texts]
            bm25 = BM25Okapi(tokenized)

            # One Chroma collection per source. Only ids that are NEW or
            # whose text actually CHANGED get sent to upsert() -- Chroma
            # only computes embeddings for documents passed to upsert, so
            # skipping unchanged ones skips their (relatively expensive)
            # embedding computation, not just the write. This is the actual
            # optimization: previously every document was re-embedded on
            # every single retriever load regardless of whether anything
            # about it had changed since last time.
            collection = client.get_or_create_collection(
                name=f"pokemon_{source}", embedding_function=embedding_fn
            )
            if texts:
                existing = collection.get(ids=ids, include=["documents"])
                existing_by_id = dict(zip(existing["ids"], existing["documents"]))

                changed_ids, changed_texts = [], []
                for doc_id, text in zip(ids, texts):
                    if existing_by_id.get(doc_id) != text:
                        changed_ids.append(doc_id)
                        changed_texts.append(text)

                if changed_ids:
                    collection.upsert(ids=changed_ids, documents=changed_texts)

                skipped = len(ids) - len(changed_ids)
                if skipped:
                    print(f"  [{source}] embedded {len(changed_ids)} new/changed, "
                          f"skipped {skipped} unchanged (already in vector store)")
                elif changed_ids:
                    print(f"  [{source}] embedded {len(changed_ids)} (first time seeing this source)")

                # Remove ids from Chroma that no longer exist in the current
                # corpus (e.g. a Pokemon variant was filtered out upstream,
                # or PokeAPI removed something) -- keeps the vector store
                # from drifting out of sync with the JSONL files over time.
                stale_ids = set(existing_by_id) - set(ids)
                if stale_ids:
                    collection.delete(ids=list(stale_ids))
                    print(f"  [{source}] removed {len(stale_ids)} stale id(s) no longer in the corpus")

            self.indexes[source] = SourceIndex(ids, texts, by_id, bm25, collection)

    def retrieve(self, query: str) -> list[dict]:
        """Pull per_source_k candidates from BM25 and vector search in EVERY
        source, then RRF-fuse the combined pool. No source can be shut out."""
        bm25_lists = []
        vec_lists = []

        for source, idx in self.indexes.items():
            bm25_scores = idx.bm25.get_scores(query.lower().split())
            top_bm25 = sorted(range(len(idx.texts)), key=lambda i: bm25_scores[i], reverse=True)[: self.per_source_k]
            bm25_lists.append([idx.ids[i] for i in top_bm25])

            if idx.texts:
                result = idx.collection.query(query_texts=[query], n_results=min(self.per_source_k, len(idx.texts)))
                vec_lists.append(result["ids"][0])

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