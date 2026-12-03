"""Unit tests for ranking metrics, proxy labels and the eval report (no model calls)."""

import numpy as np

from eval.run_eval import (
    Candidate,
    ndcg_at_k,
    parse_skills,
    precision_at_k,
    proxy_labels,
    rank_by_cosine,
    read_human_labels,
    render,
)


def test_precision_at_k_counts_good_only():
    labels = {"a": "good", "b": "bad", "c": "good", "d": "medium"}
    assert precision_at_k(["a", "b", "c", "d"], labels, k=4) == 0.5
    assert precision_at_k(["b", "d"], labels, k=2) == 0.0
    assert precision_at_k([], labels, k=10) == 0.0


def test_ndcg_matches_hand_computed_value():
    labels = {"a": "good", "b": "medium", "c": "bad"}
    # Ranking [b, a, c]: DCG = 1/log2(2) + 2/log2(3); IDCG = 2/log2(2) + 1/log2(3)
    dcg = 1 / np.log2(2) + 2 / np.log2(3)
    idcg = 2 / np.log2(2) + 1 / np.log2(3)
    assert abs(ndcg_at_k(["b", "a", "c"], labels, k=3) - dcg / idcg) < 1e-9


def test_ndcg_perfect_ranking_is_one_and_empty_labels_zero():
    labels = {"a": "good", "b": "bad"}
    assert ndcg_at_k(["a", "b"], labels, k=10) == 1.0
    assert ndcg_at_k(["a"], {}, k=10) == 0.0


def test_rank_by_cosine_orders_by_similarity():
    q = np.array([1.0, 0.0])
    vecs = np.array([[0.0, 1.0], [1.0, 0.1], [1.0, 0.0]])
    assert rank_by_cosine(q, ["x", "y", "z"], vecs) == ["z", "y", "x"]


def test_parse_skills_reads_skills_line():
    text = "Name\nSkills: Python, C++, SQL\nEducation: B.Sc."
    assert parse_skills(text) == ["python", "c++", "sql"]
    # PDF extraction collapses newlines into spaces; the parser must still find the list.
    joined = "Summary: x. Skills: Python, C++, SQL, Kubernetes basics, pytest. Education: B.Sc. Computer Science."
    assert parse_skills(joined) == ["python", "c++", "sql", "kubernetes basics", "pytest"]
    assert parse_skills("no skills here") == []


def test_proxy_labels_grade_by_stack_overlap():
    stacks = {"j1": ["Python", "Docker", "Go"], "j2": ["Python", "Java"], "j3": ["Go"]}
    labels = proxy_labels(stacks, ["python", "docker"])
    assert labels == {"j1": "good", "j2": "medium", "j3": "bad"}


def test_human_labels_ignore_blank_rows(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("job_id,company,title,city,source_url,fit_label\n1,A,B,C,D,Good\n2,A,B,C,D,\n", encoding="utf-8")
    assert read_human_labels(path) == {"1": "good"}


def test_render_reports_awaiting_labels_when_none_filled():
    cands = [Candidate("j1", "A", "T", "C", "u", "t", np.array([1.0, 0.0]), ["Python"])]
    proxy = {"j1": "good"}
    section = render({}, proxy, cands, np.array([1.0, 0.0]), per_model=[])
    assert "Awaiting labels" in section
    assert "proxy labels" in section.lower()


def test_render_computes_human_metrics_when_labels_present():
    cands = [
        Candidate("j1", "A", "T", "C", "u", "t", np.array([1.0, 0.0]), []),
        Candidate("j2", "A", "T", "C", "u", "t", np.array([0.0, 1.0]), []),
    ]
    section = render({"j1": "good", "j2": "bad"}, {}, cands, np.array([1.0, 0.0]), per_model=[],
                     human_cands=cands, human_qvec=np.array([1.0, 0.0]))
    assert "Awaiting labels" not in section
    assert "Cosine baseline Precision@10: 0.100" in section  # 1 good in top-10 of a 10-slot window
