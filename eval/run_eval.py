"""Ranking quality, latency and token usage evaluation.

Ranking quality, two sources of relevance labels:
- Human labels: fit_label in data/labeled_jobs.csv (private; see data/labeled_jobs.example.csv for the format) (good=2, medium=1, bad=0 for NDCG;
  good counts as relevant for Precision@10). Reported only once labels are filled.
- Automated fixture benchmark: a PROXY, not a human judgment. A fixture job is "good" when at least
  2 of its stack technologies appear in the fixture resume's skills, "medium" for 1, else "bad".
  Cosine ranking of the fixture ledger is scored against these proxy labels.

Latency and tokens: the LLM evaluation step is run on the top-k cosine hits for several resume
variants across each model in MODELS. p50/p95 latency and tokens per query are measured here.

Everything is measured on this machine; no numbers are estimated. Results go to eval/results.md.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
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

FIXTURE_DIR = ROOT / "tests" / "fixtures"
RESULTS = ROOT / "eval" / "results.md"
LABELS = ROOT / "data" / "labeled_jobs.csv"  # private, git-ignored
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
    stack: list[str] = field(default_factory=list)


# ---------- pure metric functions (unit-tested, no model needed) ----------

def precision_at_k(ranked_ids: list[str], labels: dict[str, str], k: int = 10) -> float:
    top = ranked_ids[:k]
    return sum(labels.get(j) == "good" for j in top) / k if top else 0.0


def ndcg_at_k(ranked_ids: list[str], labels: dict[str, str], k: int = 10) -> float:
    gains = [GAIN.get(labels.get(j, ""), 0) for j in ranked_ids[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted((GAIN.get(v, 0) for v in labels.values()), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return float(dcg / idcg) if idcg else 0.0


def rank_by_cosine(qvec: np.ndarray, ids: list[str], vectors: np.ndarray) -> list[str]:
    sims = vectors @ qvec / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(qvec))
    return [ids[i] for i in np.argsort(-sims, kind="stable")]


def parse_skills(resume_text: str) -> list[str]:
    """Read the 'Skills:' list. PDF extraction joins lines, so search the whole text, not line starts."""
    match = re.search(r"\bSkills:\s*(.*?)(?:\.\s|\.$|\n|Education:|$)", resume_text, re.IGNORECASE)
    if not match:
        return []
    return [s.strip().lower() for s in match.group(1).split(",") if s.strip()]


def proxy_labels(stacks: dict[str, list[str]], resume_skills: list[str]) -> dict[str, str]:
    """Automated relevance: count stack technologies that appear among the resume skills."""
    labels = {}
    for job_id, stack in stacks.items():
        overlap = sum(
            any(tech.lower() in skill or skill in tech.lower() for skill in resume_skills)
            for tech in stack
        )
        labels[job_id] = "good" if overlap >= 2 else "medium" if overlap == 1 else "bad"
    return labels


def read_human_labels(path: Path = LABELS) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fh:  # utf-8-sig tolerates a Windows BOM
        return {
            r["job_id"]: r["fit_label"].strip().lower()
            for r in csv.DictReader(fh)
            if r["fit_label"].strip()
        }


def ranking_metrics(ranked_ids: list[str], labels: dict[str, str]) -> dict[str, float]:
    return {"precision_at_10": precision_at_k(ranked_ids, labels), "ndcg_at_10": ndcg_at_k(ranked_ids, labels)}


# ---------- model-dependent steps ----------

def load_candidates() -> tuple[list[Candidate], LLMClient]:
    records, _ = load_ledger(FIXTURE_DIR / "Job_Ledger.sample.csv")
    cache = FIXTURE_DIR / "descriptions"
    stacks: dict[str, list[str]] = {}
    for job in records:
        payload = json.loads((cache / f"{job.job_id}.json").read_text(encoding="utf-8")) if (cache / f"{job.job_id}.json").exists() else {}
        stacks[job.job_id] = [t.strip() for t in payload.get("stack", "").split(",") if t.strip()]
        job.description = sanitize_untrusted(load_cached_description(job.job_id, cache) or "").text
    llm = LLMClient()
    vectors = np.array(llm.embed([job_document(j) for j in records]), dtype=np.float64)
    cands = [
        Candidate(j.job_id, j.company, j.title, j.city, j.source_url, job_document(j), vectors[i], stacks[j.job_id])
        for i, j in enumerate(records)
    ]
    return cands, llm


def cosine_top(query: np.ndarray, cands: list[Candidate], k: int) -> list[Candidate]:
    ids = rank_by_cosine(query, [c.job_id for c in cands], np.array([c.vector for c in cands]))[:k]
    by_id = {c.job_id: c for c in cands}
    return [by_id[i] for i in ids]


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


# ---------- reporting ----------

def render(
    human_labels: dict[str, str],
    proxy: dict[str, str],
    cands: list[Candidate],
    qvec: np.ndarray,
    per_model: list[dict],
    human_cands: list[Candidate] | None = None,
    human_qvec: np.ndarray | None = None,
) -> str:
    human_cands = human_cands or []
    ids = [c.job_id for c in cands]
    vectors = np.array([c.vector for c in cands])
    lines = [SECTION_HEADER, "",
             "Measured by `eval/run_eval.py` via local Ollama (device per model not pinned; see STATUS.md).", ""]

    lines.append("### Automated fixture benchmark (proxy labels, not human judgment)")
    cos_order = rank_by_cosine(qvec, ids, vectors)
    m = ranking_metrics(cos_order, proxy)
    good = sum(v == "good" for v in proxy.values())
    lines += [
        (f"- Fixture jobs: {len(ids)}; proxy labels: {good} good, "
         f"{sum(v == 'medium' for v in proxy.values())} medium, {sum(v == 'bad' for v in proxy.values())} bad"),
        f"- Cosine ranking Precision@10: {m['precision_at_10']:.3f}",
        f"- Cosine ranking NDCG@10: {m['ndcg_at_10']:.3f}",
        "",
    ]

    lines.append("### Human-label ranking quality (real ledger and resume)")
    if not human_labels:
        lines.append("Awaiting labels in data/labeled_jobs.csv (fit_label column is empty or the file is missing).")
    elif not human_cands:
        lines.append("Labels are filled, but data/Job_Ledger.csv or data/resume.pdf is missing; nothing scored.")
    else:
        lines.append(f"- Labeled jobs: {len(human_labels)}")
        hids = [c.job_id for c in human_cands]
        hvec = np.array([c.vector for c in human_cands])
        keep = [i for i, jid in enumerate(hids) if jid in human_labels]
        order = rank_by_cosine(human_qvec, [hids[i] for i in keep], hvec[keep])
        m = ranking_metrics(order, human_labels)
        lines += [
            f"- Cosine baseline Precision@10: {m['precision_at_10']:.3f}",
            f"- Cosine baseline NDCG@10: {m['ndcg_at_10']:.3f}",
        ]
    lines += ["",
              f"### Latency and tokens per query (top-{TOP_K} matched jobs, {len(RESUME_VARIANTS)} resume variants)",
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


def load_real_candidates(llm: LLMClient) -> list[Candidate]:
    """The real ledger, embedded the same way as ingestion (human labels refer to these jobs)."""
    from src.config import get_settings
    from src.ingestion.pipeline import resolve_ledger

    path, source = resolve_ledger()
    if source != "data":
        return []
    settings = get_settings()
    records, _ = load_ledger(path)
    for job in records:
        job.description = sanitize_untrusted(load_cached_description(job.job_id, settings.descriptions_dir) or "").text
    vectors = np.array(llm.embed([job_document(j) for j in records]), dtype=np.float64)
    return [
        Candidate(j.job_id, j.company, j.title, j.city, j.source_url, job_document(j), vectors[i])
        for i, j in enumerate(records)
    ]


# ---------- baseline comparison on the human labels ----------

BATCH = 10
# Technology terms used by the keyword-overlap baseline. A term counts when it appears, as a whole
# word, in both the resume text and the job text. Fixed in advance; not tuned on the labels.
KEYWORD_TERMS = (
    "python", "c++", "c#", "java", "kotlin", "javascript", "typescript", "sql", "linux", "react",
    "node", "docker", "kubernetes", "aws", "git", "ci/cd", "pytorch", "tensorflow", "opencv", "yolo",
    "machine learning", "deep learning", "computer vision", "postgresql", "fastapi", "android",
    "embedded", "firmware",
)
_TERM_PATTERNS = {t: re.compile(r"(?<![a-z0-9+#])" + re.escape(t) + r"(?![a-z0-9+#])") for t in KEYWORD_TERMS}


def keyword_overlap(resume_text: str, job_text: str) -> int:
    r, j = resume_text.lower(), job_text.lower()
    return sum(1 for t, p in _TERM_PATTERNS.items() if p.search(r) and p.search(j))


def cosine_sims(qvec: np.ndarray, cands: list[Candidate]) -> np.ndarray:
    vectors = np.array([c.vector for c in cands])
    return vectors @ qvec / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(qvec))


def keyword_rank(resume_text: str, cands: list[Candidate], sims: np.ndarray) -> list[str]:
    scores = [keyword_overlap(resume_text, c.text) for c in cands]
    order = sorted(range(len(cands)), key=lambda i: (-scores[i], -sims[i]))
    return [cands[i].job_id for i in order]


MAX_ATTEMPTS = 3  # the model sometimes returns valid JSON for only some jobs; re-ask for the missing ones


def llm_rank(llm: LLMClient, resume_text: str, cands: list[Candidate], sims: np.ndarray) -> tuple[list[str], dict]:
    """Score every labeled job with the LLM matcher in batches. Jobs the model omits are re-asked
    (up to MAX_ATTEMPTS per job). Anything still unscored ranks last; ties break by cosine."""
    scores: dict[str, int] = {}
    fallback_batches = 0
    retry_calls = 0
    first_pass_unscored = 0
    started = time.perf_counter()
    for start in range(0, len(cands), BATCH):
        pending = cands[start:start + BATCH]
        for attempt in range(MAX_ATTEMPTS):
            if not pending:
                break
            if attempt > 0:
                retry_calls += 1
            hits = [
                ChunkHit(job_id=c.job_id, company=c.company, title=c.title, city=c.city, date_found=None,
                         status="", source_url=c.source_url, chunk_index=0, chunk_text=c.text, score=0.0)
                for c in pending
            ]
            matches, _ = evaluate_matches(llm, resume_text, hits)
            if not matches or any(m.source != "llm" for m in matches):
                fallback_batches += 1
            for m in matches:
                scores[m.job_id] = m.score
            pending = [c for c in pending if c.job_id not in scores]
            if attempt == 0:
                first_pass_unscored += len(pending)
    order = sorted(range(len(cands)), key=lambda i: (-scores.get(cands[i].job_id, 0), -sims[i]))
    stats = {
        "batches": (len(cands) + BATCH - 1) // BATCH,
        "first_pass_unscored": first_pass_unscored,
        "retry_calls": retry_calls,
        "fallback_batches": fallback_batches,
        "unscored": sum(1 for c in cands if c.job_id not in scores),
        "seconds": time.perf_counter() - started,
    }
    return [cands[i].job_id for i in order], stats


def comparison_section(labels: dict[str, str], cands: list[Candidate], qvec: np.ndarray,
                       resume_text: str, llm: LLMClient) -> str:
    sims = cosine_sims(qvec, cands)
    ids = [c.job_id for c in cands]
    vectors = np.array([c.vector for c in cands])
    rows = [
        ("Cosine similarity", rank_by_cosine(qvec, ids, vectors)),
        ("Keyword overlap", keyword_rank(resume_text, cands, sims)),
    ]
    llm_order, stats = llm_rank(llm, resume_text, cands, sims)
    rows.append((f"LLM matcher ({llm.chat_model})", llm_order))
    lines = [
        "### Baseline comparison (same human labels, same ledger and resume)",
        "",
        f"Labeled jobs scored: {len(cands)}. Relevant for Precision@10 = label `good`.",
        "",
        "| Ranking method | Precision@10 | NDCG@10 |",
        "|---|---|---|",
    ]
    for name, order in rows:
        m = ranking_metrics(order, labels)
        lines.append(f"| {name} | {m['precision_at_10']:.3f} | {m['ndcg_at_10']:.3f} |")
    lines += [
        "",
        (f"LLM matcher: {stats['batches']} batches of up to {BATCH} jobs. First pass left "
         f"{stats['first_pass_unscored']} job(s) without a score; {stats['retry_calls']} retry call(s) "
         f"re-asked for them. Final: {stats['unscored']} unscored (ranked last), "
         f"{stats['fallback_batches']} batch(es) fell back to embedding similarity, "
         f"{stats['seconds']:.0f} s in total."),
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    from src.config import get_settings

    cands, llm = load_candidates()
    resume_base = extract_pdf_text(FIXTURE_DIR / "sample_resume.pdf")
    skills = parse_skills(resume_base)
    stacks = {c.job_id: c.stack for c in cands}
    proxy = proxy_labels(stacks, skills)
    qvec = np.array(llm.embed_one(resume_base), dtype=np.float64)

    human_labels = read_human_labels()
    human_cands: list[Candidate] = []
    human_qvec = None
    real_resume = get_settings().resume_path
    if human_labels and real_resume.exists():
        human_cands = load_real_candidates(llm)
        human_qvec = np.array(llm.embed_one(extract_pdf_text(real_resume)), dtype=np.float64)

    per_model = [model_run(m, cands, resume_base) for m in MODELS]
    section = render(human_labels, proxy, cands, qvec, per_model, human_cands, human_qvec)
    if human_cands and human_qvec is not None:
        section += "\n" + comparison_section(human_labels, human_cands, human_qvec,
                                             extract_pdf_text(real_resume), llm)
    write_results(section)
    print(section)
    return 0


if __name__ == "__main__":
    sys.exit(main())
