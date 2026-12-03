"""Export ranked matches to CSV and Markdown under exports/."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from src.agents.matcher import MatchEvaluation
from src.config import get_settings


def export_matches(matches: list[MatchEvaluation], out_dir: Path | None = None) -> dict[str, str]:
    out_dir = out_dir or get_settings().exports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_path = out_dir / f"matches-{stamp}.csv"
    md_path = out_dir / f"matches-{stamp}.md"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["rank", "job_id", "company", "title", "score", "matched_skills",
                         "missing_skills", "summary", "source_url", "chunk_index", "source"])
        for rank, m in enumerate(matches, start=1):
            cite = m.citations[0] if m.citations else None
            writer.writerow([
                rank, m.job_id, m.company, m.title, m.score,
                "; ".join(m.matched_skills), "; ".join(m.missing_skills), m.summary,
                cite.source_url if cite else "", cite.chunk_index if cite else "", m.source,
            ])

    lines = [f"# Job matches ({stamp})", ""]
    if not matches:
        lines.append("No matches.")
    for rank, m in enumerate(matches, start=1):
        cite = m.citations[0] if m.citations else None
        lines.append(f"## {rank}. {m.title} - {m.company} (score {m.score}/10)")
        lines.append(f"- Job ID: `{m.job_id}`")
        if cite:
            lines.append(f"- Source: {cite.source_url or 'n/a'} (chunk {cite.chunk_index})")
        lines.append(f"- Matched: {', '.join(m.matched_skills) or 'n/a'}")
        lines.append(f"- Missing: {', '.join(m.missing_skills) or 'n/a'}")
        lines.append(f"- Summary: {m.summary}")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"csv": str(csv_path), "markdown": str(md_path)}
