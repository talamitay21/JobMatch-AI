"""Ranking quality, latency and token usage evaluation.

- Precision@10 and NDCG@10 against eval/labeled_jobs_template.csv, only once fit_label is filled
  (good=2, medium=1, bad=0 for NDCG; good counts as relevant for Precision@10).
- Automated fixture benchmark: fixture ledger ranked by embedding cosine, and the LLM evaluation step
  run on the top-k for several resume variants across each model in MODELS.
- p95 latency and token usage per query for each model.
Everything is measured on this machine; no numbers are estimated. Results go to eval/results.md.
"""

from __future__ import annotations

import csv
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.guardrail import sanitize_untrusted
from src.agents.matcher import evaluate_matches
from src.config import get_settings
from src.ingestion.fetcher import load_cached_description
from src.ingestion.loader import load_ledger
from src.ingestion.pipeline import job_document
from src.ingestion.resume import extract_pdf_text
from src.llm.client import LLMClient
from src.vector_store import ChunkHit

RESULTS = ROOT / "eval" / "results.md"
LABELS = ROOT / "eval" / "labeled_jobs_template.csv"
SECTION_HEADER = "## Ranking quality, latency and token usage"
MODELS = ["llama3.1:8b", "qwen2.5:3b"]
TOP_K = 5
RESUME_VARIANTS = {
    "base": "",
    "data-focus": "Focus: data pipelines, SQL and analytics. ",
    "systems-focus": "Focus: Linux, C++ and systems programming. ",
}
GAIN = {"good": 2, "medium": 1, "bad": 0}


@dataclass
class Candidate:
    job_id: str
    company: str
    title: str
    city: str
    source_url: str
    text: str
    vector: np.ndarray


def load_candidates() -> tuple[list[Candidate], LLMClient]:
    fixture = ROOT / "tests" / "fixtures" / "Job_Ledger.sample.csv"
    records, _ = load_ledger(fixture)
    cache = ROOT / "tests" / "fixtures" / "descriptions"
    for job in records:
        job.description = sanitize_untrusted(load_cached_description(job.job_id, cache) or "").text
    llm = LLMClient()
    vectors = np.array(llm.embed([job_document(j) for j in records]), dtype=np.float64)
    cands = [
        Candidate(j.job_id, j.company, j.title, j.city, j.source_url, job_document(j), vectors[i])
        for i, j in enumerate(records)
    ]
    return cands, llm


def cosine_top(query: np.ndarray, cands: list[Candidate], k: int) -> list[Candidate]:
    mat = np.array([c.vector for c in cands])
    sims = mat @ query / (np.linalg.norm(mat, axis=1) * np.linalg.norm(query))
    return [cands[i] for i in np.argsort(-sims)[:k]]


def precision_at_k(ranked_ids: list[str], labels: dict[str, str], k: int = 10) -> float:
    top = ranked_ids[:k]
    return sum(labels.get(j) == "good" for j in top) / k


def ndcg_at_k(ranked_ids: list[str], labels: dict[str, str], k: int = 10) -> float:
    gains = [GAIN.get(labels.get(j, ""), 0) for j in ranked_ids[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted((GAIN.get(v, 0) for v in labels.values()), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return float(dcg / idcg) if idcg else 0.0


def read_labels() -> dict[str, str]:
    if not LABELS.exists():
        return {}
    with LABELS.open(encoding="utf-8", newline="") as fh:
        return {r["job_id"]: r["fit_label"].strip().lower() for r in csv.DictReader(fh) if r["fit_label"].strip()}


def model_run(model: str, cands: list[Candidate], resume_base: str) -> dict:
    settings = get_settings().model_copy(update={"chat_model": model})
    llm = LLMClient(settings=settings)
    latencies, tokens, valid, total = [], [], 0, 0
    for prefix in RESUME_VARIANTS.values():
        resume = prefix + resume_base
        query_vec = np.array(llm.embed_one(resume), dtype=np.float64)
        hits = [
            ChunkHit(job_id=c.job_id, company=c.company, title=c.title, city=c.city, date_found=None,
                     status="", source_url=c.source_url, chunk_index=0, chunk_text=c.text,
                     score=float(np.dot(c.vector, query_vec) / (np.linalg.norm(c.vector) * np.linalg.norm(query_vec))))
            for c in cosine_top(query_vec, cands, TOP_K)
        ]
        before = llm.usage.total_tokens
        started = time.perf_counter()
        matches, warnings = evaluate_matches(llm, resume, hits)
        latencies.append((time.perf_counter() - started) * 1000)
        tokens.append(llm.usage.total_tokens - before)
        total += 1
        valid += int(all(m.source == "llm" for m in matches) and not any("unparseable" in w for w in warnings))
    return {
        "model": model,
        "queries": total,
        "p50_ms": float(statistics.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "tokens_per_query": float(statistics.mean(tokens)),
        "valid_llm_rate": valid / total,
    }


def render(labels: dict[str, str], cands: list[Candidate], per_model: list[dict], resume_base: str) -> str:
    lines = [SECTION_HEADER, "", "Measured by `eval/run_eval.py` on this machine via local Ollama (device per model not pinned; see STATUS.md).", ""]
    lines.append("### Label-based ranking quality")
    if not labels:
        lines.append("Awaiting labels in eval/labeled_jobs_template.csv (fit_label column is empty).")
    else:
        labeled = [c for c in cands if c.job_id in labels]
        mat = np.array([c.vector for c in labeled])
        qvec = np.array(LLMClient().embed_one(resume_base), dtype=np.float64)
        order = [labeled[i].job_id for i in np.argsort(-(mat @ qvec / (np.linalg.norm(mat, axis=1) * np.linalg.norm(qvec))))]
        lines.append(f"- Labeled jobs: {len(labels)}")
        lines.append(f"- Cosine baseline Precision@10: {precision_at_k(order, labels):.3f}")
        lines.append(f"- Cosine baseline NDCG@10: {ndcg_at_k(order, labels):.3f}")
    lines += ["", f"### Latency and tokens per query (top-{TOP_K} matched jobs, {len(RESUME_VARIANTS)} resume variants)",
              "", "| Model | Queries | p50 latency (ms) | p95 latency (ms) | Tokens/query | Valid LLM output rate | Estimated cost |",
              "|---|---|---|---|---|---|---|"]
    for r in per_model:
        lines.append(
            f"| {r['model']} | {r['queries']} | {r['p50_ms']:.0f} | {r['p95_ms']:.0f} | "
            f"{r['tokens_per_query']:.0f} | {r['valid_llm_rate']:.0%} | $0 (local Ollama) |"
        )
    lines.append("")
    lines.append("p95 over only a few queries is a rough upper bound, not a stable percentile.")
    return "\n".join(lines) + "\n"


def write_results(section: str) -> None:
    text = RESULTS.read_text(encoding="utf-8") if RESULTS.exists() else "# Evaluation results\n\n"
    if SECTION_HEADER in text:
        head, _, rest = text.partition(SECTION_HEADER)
        nxt = rest.find("\n## ")
        text = head + section + (rest[nxt:] if nxt != -1 else "")
    else:
        text = text.rstrip() + "\n\n" + section
    RESULTS.write_text(text, encoding="utf-8")


def main() -> int:
    cands, _ = load_candidates()
    resume_base = extract_pdf_text(ROOT / "tests" / "fixtures" / "sample_resume.pdf")
    per_model = [model_run(m, cands, resume_base) for m in MODELS]
    section = render(read_labels(), cands, per_model, resume_base)
    write_results(section)
    print(section)
    return 0


if __name__ == "__main__":
    sys.exit(main())
