# Pokemon RAG —  Retrieval-Augmented Generation System

A domain-specific "ask-my-Pokedex" RAG system built to demonstrate
production RAG engineering practices: hybrid retrieval, re-ranking,
citation-gated generation, a golden evaluation dataset scored with RAGAS,
and an automated data-refresh pipeline.

## Architecture

[![PokeRAG architecture diagram](docs/architecture.svg)](https://abhiram291.github.io/Pokemon-rag/)

**[Explore the interactive architecture →](https://abhiram291.github.io/Pokemon-rag/)**
Click any component for an explanation and a link to the exact source lines.

**[View the code-health report →](https://abhiram291.github.io/Pokemon-rag/code-health.html)**
Dependency star map, 3D module view and complexity findings, generated with
[Archify](https://github.com/tt-a1i/archify). Both pages are snapshots of commit
`24e4865`; see [Regenerating the architecture docs](#regenerating-the-architecture-docs).

| [Atlas: every file and dependency →](https://abhiram291.github.io/Pokemon-rag/code-health.html#atlas) | [Atlas 3D: modules by dependency layer →](https://abhiram291.github.io/Pokemon-rag/code-health.html#atlas3d) |
|---|---|
| [![Atlas star map of the PokeRAG files](docs/images/atlas.png)](https://abhiram291.github.io/Pokemon-rag/code-health.html#atlas) | [![Atlas 3D view of the PokeRAG modules](docs/images/atlas-3d.png)](https://abhiram291.github.io/Pokemon-rag/code-health.html#atlas3d) |

<details>
<summary>Text version</summary>

```
PokeAPI CSVs (184 files)
        |
   10 builder scripts  ->  10 JSONL files (7,103 documents)
        |
Federated hybrid retriever (BM25 + sentence-transformer embeddings via
Chroma, one index PER document source, fused with Reciprocal Rank Fusion)
        |
Cross-encoder-style reranker
        |
Citation gate  ->  declines if nothing scores above threshold
        |
Generation (Gemini)  ->  cited, grounded answer
```

</details>

A separate **evaluation harness** (`eval/`) runs a 26-question golden
dataset through the exact same pipeline and scores it with RAGAS
(faithfulness), and a **refresh pipeline** (`refresh_pipeline.py`) detects
upstream PokeAPI changes and rebuilds only what's affected.

## What's in this folder

**Data (7,103 documents across 10 JSONL files, already built)**
`pokemon_docs.jsonl`, `move_docs.jsonl`, `item_docs.jsonl`,
`type_efficacy_docs.jsonl`, `evolution_docs.jsonl`, `nature_docs.jsonl`,
`form_docs.jsonl`, `learnset_docs.jsonl`, `held_item_docs.jsonl`,
`historical_changes_docs.jsonl`

**Data pipeline**
- `common.py` — shared CSV-loading helpers
- `build_pokemon_docs.py` ... `build_historical_changes_docs.py` (10 builders)
- `build_all.py` — runs all 10 in sequence, from scratch
- `download_pokeapi_csvs.py` — downloads PokeAPI's CSVs via tarball (no git
  version dependency)

**Retrieval pipeline**
- `load_corpus.py` — loads all JSONL files into one tagged corpus
- `retriever.py` — `FederatedHybridRetriever`: BM25 + real
  `sentence-transformers` embeddings via Chroma, a SEPARATE index per
  document source (prevents large sources from crowding out small ones),
  fused with RRF. Skips re-embedding unchanged documents on every load.
- `retriever_tfidf.py` — lighter TF-IDF fallback (no PyTorch/HF download
  needed), same interface, kept as a backup
- `reranker.py` — reranks candidates, applies the citation gate
- `prompts/system_answer.yaml` + `prompt_loader.py` — versioned prompt
- `generation.py` — Gemini-based answer generation (free tier)
- `generation_anthropic.py` — Claude-based alternative, kept as a backup
- `ask.py` — CLI entrypoint tying the whole pipeline together

**Evaluation** (`eval/`)
- `golden_dataset.jsonl` — 26 hand-verified Q&A pairs spanning every
  document source, plus adversarial/unanswerable questions
- `run_eval.py` — runs the golden set through the real pipeline, scores
  with RAGAS (faithfulness), checks the citation gate correctly declines
  adversarial questions, caches successful generations, gates pass/fail
  on a faithfulness threshold
- `requirements.txt` — eval-specific dependencies (ragas, langchain, etc.)

**Refresh pipeline**
- `refresh_pipeline.py` — hashes all 184 PokeAPI CSVs against a saved
  manifest, reruns ONLY the builder scripts whose source data actually
  changed, and reports exactly which documents were added/removed/modified

## Verified results (real runs, not projected)

- **Retrieval/citation gate**: 22/22 real questions correctly answered,
  4/4 adversarial questions correctly declined (26/26 total)
- **RAGAS faithfulness**: 0.921 average across 22 scored questions
  (18/22 scored a perfect 1.0)
- **Refresh pipeline**: correctly detected a single simulated CSV change
  and rebuilt only 1 of 10 builders; correctly detected zero changes on
  a clean re-run against live-downloaded data
- **Fixed bugs found via testing, not assumed away**: near-duplicate
  Pokemon variants crowding retrieval results; evolution chains chunked
  too coarsely to answer specific evolution questions; a PokeAPI data
  quirk (duplicate item ids); a chunking gap that made "what is X weak
  to" unanswerable until type weaknesses were denormalized into each
  Pokemon's own document; a bug where failed API calls were scored as
  fake 0.0 faithfulness instead of being excluded

## Environment setup

```bash
conda create -n pokemon-rag python=3.11
conda activate pokemon-rag
pip install -r requirements.txt
```

(A dedicated environment avoids a real TensorFlow/protobuf conflict that
occurs when installing `sentence-transformers` into Anaconda's crowded
`base` environment.)

## Quickstart

```bash
python ask.py "what level does Pikachu learn Thunderbolt"
```

First run downloads the ~90MB embedding model and embeds the corpus
(one-time cost). Retrieval, reranking, and the citation gate work with no
API key. Generation needs one — see below.

## Setting up generation

`generation.py` and the RAGAS judge both use **`gemini-3.5-flash-lite`**
(Google's free tier — no credit card required):

```bash
export GEMINI_API_KEY="your-key-here"
```

Get a free key at https://aistudio.google.com/apikey. Google periodically
retires older model names — if you hit a `404 NOT_FOUND`, the error
message tells you exactly which model name to switch to; update the
`MODEL` constant in `generation.py` and `JUDGE_MODEL` in `eval/run_eval.py`
accordingly.

## Running the evaluation

```bash
pip install -r eval/requirements.txt
python eval/run_eval.py --limit 5 --metrics faithfulness   # cheap first test
python eval/run_eval.py                                     # full run
```

RAGAS makes multiple API calls per question (it decomposes answers into
individual claims and verifies each one), so free-tier daily/per-minute
quotas matter here — `--limit` and `--metrics faithfulness` (vs `all`)
control how much quota a run spends. Successful generations are cached in
`eval/results/answer_cache.json` so re-runs don't re-spend quota on
questions that already succeeded.

## Keeping the knowledge base current

```bash
python refresh_pipeline.py
```

Downloads the latest PokeAPI CSVs, hashes all 184 against the last known
state, and rebuilds only the JSONL files whose source data actually
changed — not all 10 every time. Shows before/after text samples for
anything that changed, not just a count. Run this periodically (manually
for now; a scheduled GitHub Actions workflow is the natural next step
once this is in a repo — see below).

## Known limitations / not yet built

- **CI/CD quality gate**: `run_eval.py` already exits non-zero on
  failure, ready to gate a PR — just needs a GitHub Actions workflow
  wired up (see "Pushing to GitHub" below for the prerequisite).
- **Competitive strategy layer** (Smogon tier lists, counters, team
  building): not in PokeAPI at all — would need a scrape/fetch pipeline
  against prose sources, with its own licensing considerations.
- **Vector-store incremental sync**: the refresh pipeline keeps JSONL
  files current; `retriever.py` skips re-embedding unchanged documents
  on load, but a changed JSONL still requires restarting `ask.py` to
  pick it up — no live file-watching yet.
- **Location/encounter data, berries, contests**: explicitly excluded
  from scope.

## Tech stack

Python 3.11 · BM25 (rank_bm25) · sentence-transformers + ChromaDB ·
Google Gemini API · RAGAS · PokeAPI (data source)

## Regenerating the architecture docs

`docs/` holds the published architecture diagram (`index.html`), its static
image (`architecture.svg`), the code-health report (`code-health.html`) and the
diagram source (`architecture.json`). They are served with GitHub Pages from
the `docs/` folder. With the [Archify](https://github.com/tt-a1i/archify)
skill installed (`<archify>` below is its install folder):

```bash
# Rebuild the diagram after editing docs/architecture.json
# (also update meta.repository.revision to the new commit)
node <archify>/bin/archify.mjs finalize architecture docs/architecture.json docs/index.html --repo-root . --quality showcase
node <archify>/bin/export-svg.mjs docs/index.html docs/architecture.svg auto

# Re-run the code-health analysis, then copy the report into docs/
node <archify>/bin/archify.mjs code-analysis prepare . --out .archify/analysis --language py --ir docs/architecture.json
cp .archify/analysis/analysis/repo.analysis.html docs/code-health.html
```

The analysis report embeds the local paths it was run with; replace them
before committing a new copy. The published `docs/code-health.html` also
carries a small added script (`<script id="pokerag-view-links">`, just before
`</body>`) that lets `#atlas` and `#atlas3d` links open those tabs; copy it
into a regenerated report to keep the README links working.
