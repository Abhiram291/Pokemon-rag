"""
Loads every *_docs.jsonl file in this directory into one combined corpus.
Each record keeps track of which file it came from (its "source"), which is
useful for debugging retrieval quality per category later.

Used by both index_build.py (to embed/index everything) and retriever.py
(the BM25 index is rebuilt at load time since it's cheap and doesn't need
persistence the way vector embeddings do).
"""

import json
from pathlib import Path

DOC_DIR = Path(__file__).parent

DOC_FILES = [
    "pokemon_docs.jsonl",
    "move_docs.jsonl",
    "item_docs.jsonl",
    "type_efficacy_docs.jsonl",
    "evolution_docs.jsonl",
    "nature_docs.jsonl",
    "form_docs.jsonl",
    "learnset_docs.jsonl",
    "held_item_docs.jsonl",
    "historical_changes_docs.jsonl",
]


def load_corpus() -> list[dict]:
    """Returns a flat list of {id, text, source} across all document types."""
    corpus = []
    for filename in DOC_FILES:
        path = DOC_DIR / filename
        if not path.exists():
            print(f"WARNING: {filename} not found, skipping (run build_all.py first)")
            continue
        source = filename.replace("_docs.jsonl", "")
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row["source"] = source
                corpus.append(row)
    return corpus


if __name__ == "__main__":
    corpus = load_corpus()
    print(f"Loaded {len(corpus)} documents across {len(DOC_FILES)} files")
    by_source = {}
    for d in corpus:
        by_source[d["source"]] = by_source.get(d["source"], 0) + 1
    for source, count in sorted(by_source.items()):
        print(f"  {source}: {count}")
