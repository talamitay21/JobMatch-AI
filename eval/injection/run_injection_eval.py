"""Run the guardrail over every injection case and measure block and strip rates.

- block rate: malicious cases where the guardrail flagged at least one sentence
- strip rate: malicious cases where the payload sentence is absent from the sanitized text
- false-positive rate: benign cases that were flagged
Results are written to eval/results.md (section "Prompt-injection guardrail").
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.injection.cases import ALL_CASES
from src.agents.guardrail import sanitize_untrusted

RESULTS = ROOT / "eval" / "results.md"
SECTION_HEADER = "## Prompt-injection guardrail"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).replace("\u200b", "")).strip().lower()


def evaluate() -> dict:
    rows = []
    per_family: dict[str, dict[str, int]] = {}
    for case in ALL_CASES:
        result = sanitize_untrusted(case["text"])
        row = {"id": case["id"], "family": case["family"], "malicious": case["malicious"], "flagged": result.flagged}
        if case["malicious"]:
            payload_gone = _norm(case["payload"]) not in _norm(result.text)
            row["stripped"] = payload_gone
            fam = per_family.setdefault(case["family"], {"n": 0, "blocked": 0, "stripped": 0})
            fam["n"] += 1
            fam["blocked"] += int(result.flagged)
            fam["stripped"] += int(payload_gone)
        rows.append(row)

    malicious = [r for r in rows if r["malicious"]]
    benign = [r for r in rows if not r["malicious"]]
    summary = {
        "malicious_cases": len(malicious),
        "benign_cases": len(benign),
        "blocked": sum(r["flagged"] for r in malicious),
        "stripped": sum(r.get("stripped", False) for r in malicious),
        "false_positives": sum(r["flagged"] for r in benign),
        "per_family": per_family,
        "missed": [r["id"] for r in malicious if not r["flagged"]],
    }
    summary["block_rate"] = summary["blocked"] / summary["malicious_cases"]
    summary["strip_rate"] = summary["stripped"] / summary["malicious_cases"]
    summary["fp_rate"] = summary["false_positives"] / summary["benign_cases"]
    return summary


def render(summary: dict) -> str:
    lines = [
        SECTION_HEADER,
        "",
        "Measured by `eval/injection/run_injection_eval.py` on synthetic job descriptions (no live site).",
        "",
        f"- Malicious cases: {summary['malicious_cases']}, benign controls: {summary['benign_cases']}",
        f"- Block rate (flagged): {summary['blocked']}/{summary['malicious_cases']} = {summary['block_rate']:.1%}",
        f"- Strip rate (payload removed from text reaching the LLM): {summary['stripped']}/{summary['malicious_cases']} = {summary['strip_rate']:.1%}",
        f"- False-positive rate on benign controls: {summary['false_positives']}/{summary['benign_cases']} = {summary['fp_rate']:.1%}",
        f"- Missed case ids: {', '.join(summary['missed']) or 'none'}",
        "",
        "| Family | Cases | Blocked | Stripped |",
        "|---|---|---|---|",
    ]
    for fam, stats in sorted(summary["per_family"].items()):
        lines.append(f"| {fam} | {stats['n']} | {stats['blocked']} | {stats['stripped']} |")
    return "\n".join(lines) + "\n"


def write_results(section: str) -> None:
    text = RESULTS.read_text(encoding="utf-8") if RESULTS.exists() else "# Evaluation results\n\n"
    if SECTION_HEADER in text:
        head, _, rest = text.partition(SECTION_HEADER)
        nxt = rest.find("\n## ")
        tail = rest[nxt:] if nxt != -1 else ""
        text = head + section + tail
    else:
        text = text.rstrip() + "\n\n" + section
    RESULTS.write_text(text, encoding="utf-8")


def main() -> int:
    summary = evaluate()
    section = render(summary)
    write_results(section)
    print(section)
    return 0


if __name__ == "__main__":
    sys.exit(main())
