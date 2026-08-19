"""
Offline evaluation: runs every question in golden_dataset.jsonl through the
REAL pipeline (retriever -> reranker -> citation gate -> generation, the
exact same code ask.py uses), then scores the results with RAGAS.

This is the piece that turns "I tried a few questions and they looked
right" into a repeatable, quantified metric -- and it's what a CI/CD
quality gate (a later milestone) would run on every PR.

Metrics computed (faithfulness by default, others opt-in -- see --metrics):
  - faithfulness: does the generated answer only say things actually
    supported by the retrieved chunks? (the core RAG-specific metric --
    catches hallucination even when the answer READS fine)
  - answer_relevancy: does the answer actually address the question asked?
  - context_precision: were the retrieved chunks the right ones, or was
    the model working from noise?

Declined answers (citation gate said no) are scored separately as a
pass/fail on "did it correctly decline the adversarial questions" rather
than run through RAGAS's answer-quality metrics, which assume an answer
was actually given.

IMPLEMENTATION NOTE: this uses RAGAS's modern per-sample scoring API
(ragas.metrics.collections + llm_factory), NOT the older evaluate()/
Dataset-based batch API, which throws "LLM is not set" with a LangChain-
wrapped Gemini model in this RAGAS version -- a real bug in the legacy
compat layer, not a config mistake.

QUOTA NOTE (important, read this if you hit 429 RESOURCE_EXHAUSTED):
Google's free tier enforces a REQUESTS-PER-DAY limit per project PER
MODEL -- as of late 2025/2026 this has been cut to as low as ~20/day for
some Flash models on free accounts. This resets at midnight Pacific time;
no amount of retrying today will fix it. Two things this script does to
cope:
  1. The RAGAS judge uses a DIFFERENT model name (JUDGE_MODEL below) than
     whatever generation.py uses for ask.py -- daily quotas are tracked
     per model, so this gives the judge its own separate budget instead
     of sharing/competing with generation's calls.
  2. --limit N and --metrics let you deliberately score a small subset
     with just the most important metric, so you can get SOME signal
     without needing dozens of calls in one run.
If you still hit 429s, either wait for the daily reset, add billing to
raise your quota, or pass a smaller --limit.

Scoring is done ONE QUESTION AT A TIME (not concurrently) to stay under
requests-per-minute limits too.

Requires GEMINI_API_KEY. Usage:
  python eval/run_eval.py                       # faithfulness only, all answerable questions
  python eval/run_eval.py --limit 5              # faithfulness only, first 5 questions
  python eval/run_eval.py --metrics all          # all 3 metrics (3x the calls)
  python eval/run_eval.py --limit 3 --metrics all
"""

import argparse
import json
import math
import os
import sys
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # so we can import the real pipeline

from load_corpus import load_corpus
from retriever import FederatedHybridRetriever
from reranker import Reranker, citation_gate
from generation import generate_answer

GOLDEN_PATH = Path(__file__).parent / "golden_dataset.jsonl"
RESULTS_PATH = Path(__file__).parent / "results" / "latest.json"
ANSWER_CACHE_PATH = Path(__file__).parent / "results" / "answer_cache.json"
FAITHFULNESS_THRESHOLD = 0.75  # used later by the CI/CD gate milestone
GEMINI_OPENAI_COMPAT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Different from generation.py's model on purpose -- see QUOTA NOTE above.
# Flash-Lite tends to carry a separate (and sometimes larger) free daily
# quota than full Flash models, and using a different name guarantees a
# separate bucket from whatever generation.py is using regardless.
JUDGE_MODEL = "gemini-3.5-flash-lite"


def load_golden(path=GOLDEN_PATH):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_answer_cache() -> dict:
    """Successful (question -> answer) pairs from previous runs. Because
    generation.py's model has a very tight free daily quota (see QUOTA
    NOTE), re-generating an answer we already got successfully last run
    just wastes quota that could go toward questions that haven't
    succeeded yet. Delete this file if you want a fully fresh run."""
    if ANSWER_CACHE_PATH.exists():
        with open(ANSWER_CACHE_PATH) as f:
            return json.load(f)
    return {}


def save_answer_cache(cache: dict) -> None:
    ANSWER_CACHE_PATH.parent.mkdir(exist_ok=True)
    with open(ANSWER_CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def run_pipeline(question: str, retriever, reranker, answer_cache: dict):
    """Same three steps ask.py runs: retrieve -> rerank -> gate -> generate.
    Retrieval/rerank/gate always run fresh (they're free, local, and we
    want current scores). Generation is cached by question text -- if we
    already got a real (non-error) answer for this exact question in a
    previous run, reuse it instead of spending quota again."""
    candidates = retriever.retrieve(question)
    reranked = reranker.rerank(question, candidates)
    gate_result = citation_gate(reranked)
    top_score = reranked[0]["rerank_score"] if reranked else 0.0

    if gate_result["decision"] == "decline":
        return {"answered": False, "answer": gate_result["message"], "contexts": [], "top_score": top_score}

    contexts = [c["text"] for c in gate_result["supporting_chunks"]]

    if question in answer_cache:
        return {"answered": True, "answer": answer_cache[question], "contexts": contexts,
                "top_score": top_score, "from_cache": True}

    try:
        answer_text = generate_answer(question, gate_result["supporting_chunks"])
        if not answer_text.startswith("[generation failed"):
            answer_cache[question] = answer_text  # write-through: saved even if a LATER question fails
    except Exception as e:
        answer_text = f"[generation failed: {e}]"
    return {"answered": True, "answer": answer_text, "contexts": contexts, "top_score": top_score, "from_cache": False}




def build_ragas_judges():
    """Builds the RAGAS judge LLM + embeddings using the modern, verified-
    working construction path: Gemini via its OpenAI-compatible endpoint
    (so RAGAS's default 'instructor' adapter handles it, no litellm routing
    needed) for the LLM, and a local sentence-transformers model for
    embeddings (so no second API key/account is needed for that half).
    Uses JUDGE_MODEL, deliberately different from generation.py's model --
    see the QUOTA NOTE in the module docstring."""
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.embeddings import HuggingFaceEmbeddings

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    # AsyncOpenAI, not OpenAI -- ascore()/agenerate() need an async-capable client.
    client = AsyncOpenAI(api_key=api_key, base_url=GEMINI_OPENAI_COMPAT_BASE_URL)
    judge_llm = llm_factory(JUDGE_MODEL, client=client)
    judge_embeddings = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")
    return judge_llm, judge_embeddings


async def score_answerable_records(answerable_records: list[dict], metrics: set[str]) -> tuple[list[dict], dict]:
    """Scores each answerable question ONE AT A TIME against the requested
    RAGAS metrics (a subset of {faithfulness, answer_relevancy,
    context_precision}). Returns per-question results plus averaged
    scores. A failure on one question/metric is recorded and skipped
    rather than aborting the whole run.

    Includes a deliberate pause between questions: RAGAS's faithfulness
    metric makes MULTIPLE internal LLM calls per question (it decomposes
    the answer into individual claims, then verifies each one separately),
    so even scoring "one question at a time" can burst past a per-minute
    quota (e.g. 15 RPM) well before 15 top-level questions have run."""
    from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecisionWithoutReference

    judge_llm, judge_embeddings = build_ragas_judges()
    faithfulness_metric = Faithfulness(llm=judge_llm) if "faithfulness" in metrics else None
    relevancy_metric = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings) if "answer_relevancy" in metrics else None
    precision_metric = ContextPrecisionWithoutReference(llm=judge_llm) if "context_precision" in metrics else None

    per_question = []
    totals = {m: [] for m in metrics}

    for i, record in enumerate(answerable_records, 1):
        q, a, ctx = record["question"], record["answer"], record["contexts"]
        print(f"  [{i}/{len(answerable_records)}] scoring: {q}")
        row_scores = {}

        if i > 1:
            await asyncio.sleep(8)  # stay under per-minute judge-model limits (see docstring)

        if faithfulness_metric is not None:
            try:
                result = await faithfulness_metric.ascore(user_input=q, response=a, retrieved_contexts=ctx)
                row_scores["faithfulness"] = result.value
                totals["faithfulness"].append(result.value)
            except Exception as e:
                print(f"      faithfulness FAILED: {e}")

        if relevancy_metric is not None:
            try:
                result = await relevancy_metric.ascore(user_input=q, response=a)
                row_scores["answer_relevancy"] = result.value
                totals["answer_relevancy"].append(result.value)
            except Exception as e:
                print(f"      answer_relevancy FAILED: {e}")

        if precision_metric is not None:
            try:
                result = await precision_metric.ascore(user_input=q, response=a, retrieved_contexts=ctx)
                row_scores["context_precision"] = result.value
                totals["context_precision"].append(result.value)
            except Exception as e:
                print(f"      context_precision FAILED: {e}")

        print(f"      -> {row_scores}")
        # Save the actual generated answer + contexts so low scores are
        # debuggable later -- score alone doesn't tell you WHY it failed.
        low_score = any(v is not None and v < FAITHFULNESS_THRESHOLD for v in row_scores.values())
        if low_score:
            print(f"      LOW SCORE -- answer was: {a}")
            print(f"      LOW SCORE -- retrieved context was: {' | '.join(ctx)[:300]}")
        per_question.append({
            "question": q, "answer": a, "contexts": ctx,
            "ground_truth": record.get("ground_truth"), **row_scores,
        })

    averages = {
        metric: (sum(vals) / len(vals) if vals else None)
        for metric, vals in totals.items()
    }
    return per_question, averages


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None,
                         help="Only RAGAS-score the first N answerable questions (retrieval/decline-path "
                              "check still runs on all questions). Use this to stay within a small daily "
                              "API quota -- see QUOTA NOTE in this file.")
    parser.add_argument("--metrics", choices=["faithfulness", "all"], default="faithfulness",
                         help="Which RAGAS metrics to score. 'faithfulness' (default) is the single most "
                              "important metric and uses 1/3 the API calls of 'all'.")
    return parser.parse_args()


def main():
    args = parse_args()
    metrics = {"faithfulness"} if args.metrics == "faithfulness" else {
        "faithfulness", "answer_relevancy", "context_precision"
    }

    golden = load_golden()
    print(f"Loaded {len(golden)} golden questions")
    print(f"RAGAS judge model: {JUDGE_MODEL} (separate daily quota from generation.py's model)")
    print(f"Scoring metrics: {sorted(metrics)}" + (f" | limit: {args.limit}" if args.limit else ""))

    print("\nLoading corpus and building indexes (this embeds the full corpus on first run)...")
    corpus = load_corpus()
    retriever = FederatedHybridRetriever(corpus)
    reranker = Reranker(top_n=5)

    answer_cache = load_answer_cache()
    if answer_cache:
        print(f"Loaded {len(answer_cache)} cached answer(s) from a previous run -- these won't re-spend quota.")

    answerable_records = []  # for RAGAS scoring
    adversarial_results = []  # scored separately: did it correctly decline?
    generation_failures = []  # answers that never actually generated -- excluded from RAGAS, reported separately

    for row in golden:
        print(f"  [{row['id']}] {row['question']}")
        result = run_pipeline(row["question"], retriever, reranker, answer_cache)
        cache_tag = " (cached)" if result.get("from_cache") else ""
        print(f"      -> {'answered' if result['answered'] else 'DECLINED'} (top score: {result['top_score']:.3f}){cache_tag}")

        is_adversarial = row["difficulty"] == "adversarial"
        if is_adversarial:
            correctly_declined = not result["answered"]
            adversarial_results.append({
                "id": row["id"], "question": row["question"],
                "correctly_declined": correctly_declined,
                "actual_response": result["answer"],
            })
        else:
            if not result["answered"]:
                adversarial_results.append({
                    "id": row["id"], "question": row["question"],
                    "correctly_declined": False,  # this SHOULD have been answered
                    "actual_response": result["answer"],
                    "note": "unexpected decline on an answerable question",
                })
                continue
            # generate_answer() failed (usually quota exhaustion) -- the
            # "answer" is an error string, not a real answer. Scoring an
            # error message's faithfulness is meaningless AND wastes a
            # RAGAS/judge API call, so exclude it entirely rather than
            # letting it drag the average down with a bogus 0.0.
            if result["answer"].startswith("[generation failed"):
                generation_failures.append({"id": row["id"], "question": row["question"], "error": result["answer"]})
                continue
            answerable_records.append({
                "question": row["question"],
                "answer": result["answer"],
                "contexts": result["contexts"],
                "ground_truth": row["ground_truth"],
            })

    if generation_failures:
        print(f"\n{len(generation_failures)} question(s) never got a real answer (generation call failed, "
              f"usually quota exhaustion) -- excluded from RAGAS scoring, not counted as faithfulness failures:")
        for f in generation_failures:
            print(f"  [{f['id']}] {f['question']}")

    save_answer_cache(answer_cache)
    print(f"\nAnswer cache now has {len(answer_cache)} question(s) saved to {ANSWER_CACHE_PATH} "
          f"-- re-running this script will reuse these instead of re-spending generation quota.")

    # --- Adversarial / decline-path scoring (always runs on everything -- free, no API cost beyond generation) ---
    adv_total = len(adversarial_results)
    adv_correct = sum(1 for r in adversarial_results if r["correctly_declined"])
    print(f"\nDecline-path check: {adv_correct}/{adv_total} correct")
    for r in adversarial_results:
        if not r["correctly_declined"]:
            print(f"  MISS [{r['id']}] {r['question']}")

    # --- RAGAS scoring on the answerable questions (sequential, subset if --limit given) ---
    scored_records = answerable_records[: args.limit] if args.limit else answerable_records
    skipped_count = len(answerable_records) - len(scored_records)

    ragas_scores = {}
    per_question_scores = []
    if scored_records:
        print(f"\nScoring {len(scored_records)} of {len(answerable_records)} answerable questions with RAGAS"
              + (f" ({skipped_count} skipped due to --limit)" if skipped_count else "") + "...")
        per_question_scores, ragas_scores = asyncio.run(score_answerable_records(scored_records, metrics))

        print("\nRAGAS scores (averaged across scored questions):")
        for metric, score in ragas_scores.items():
            if score is not None:
                print(f"  {metric}: {score:.3f}")
            else:
                print(f"  {metric}: no successful scores (all failed -- see FAILED lines above, "
                      f"likely a quota/rate-limit issue -- see QUOTA NOTE in this file)")

    # --- Write results ---
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    summary = {
        "total_questions": len(golden),
        "answerable_total": len(answerable_records),
        "answerable_scored": len(scored_records),
        "decline_path_correct": f"{adv_correct}/{adv_total}",
        "generation_failures": generation_failures,
        "ragas_scores": ragas_scores,
        "per_question_scores": per_question_scores,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults written to {RESULTS_PATH}")

    # --- Gate check (used later by CI/CD) ---
    faithfulness_score = ragas_scores.get("faithfulness")
    faithfulness_valid = faithfulness_score is not None and not (
        isinstance(faithfulness_score, float) and math.isnan(faithfulness_score)
    )

    if not faithfulness_valid:
        print(f"\nFAIL: faithfulness score is missing or invalid ({faithfulness_score}) -- "
              f"this is NOT a real pass. Check the FAILED lines above for the actual cause "
              f"(quota exhaustion is the most likely one -- see QUOTA NOTE in this file).")
        sys.exit(1)
    if faithfulness_score < FAITHFULNESS_THRESHOLD:
        print(f"\nFAIL: faithfulness {faithfulness_score:.3f} < {FAITHFULNESS_THRESHOLD}")
        sys.exit(1)
    if adv_correct < adv_total:
        print(f"\nFAIL: {adv_total - adv_correct} decline-path check(s) failed")
        sys.exit(1)
    print("\nPASS")


if __name__ == "__main__":
    main()