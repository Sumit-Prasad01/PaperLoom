"""Server-side PaperLoom export builders (keeps python-docx/ZIP/LaTeX out of Streamlit)."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import zipfile
from datetime import UTC, datetime
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from src.paperloom.utils.exporters import (
    build_bibtex,
    build_lit_review_docx,
    build_lit_review_latex,
    build_lit_review_markdown,
    build_ris,
    normalize_review_text,
    parse_zotero_bibtex,
    parse_zotero_csv,
    strip_xml_control_chars,
)
from src.paperloom.utils.text_utils import clean_paper_title

_EXPORT_FORMAT_VERSION = "2.0"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _safe_export_stem(raw: str, *, fallback: str = "paperloom", max_len: int = 48) -> str:
    base = os.path.basename(clean_paper_title(raw or fallback, default=fallback))
    cleaned = _SAFE_NAME_RE.sub("_", base.replace("..", "_")).strip("._-")
    return cleaned[:max_len] or fallback


def _safe_csv_cell(val: Any) -> Any:
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    text = str(val)
    if text.startswith(_CSV_FORMULA_PREFIXES):
        try:
            float(text)
            return text
        except ValueError:
            return "'" + text
    return text


def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{float(val):.0%}"
    return "N/A"


def build_summary_txt(paper: dict[str, Any]) -> str:
    filename = clean_paper_title(str(paper.get("filename") or "paper"), default="paper")
    entities = paper.get("entities") or {}
    quality = float(paper.get("quality_score") or 0.0)
    lines = [
        f"PAPER SUMMARY: {filename}",
        "=" * 60,
        f"Quality Score:      {quality:.1f}/10",
        f"Faithfulness:       {_fmt_pct(paper.get('faithfulness_score'))}",
        f"Hallucination Rate: {_fmt_pct(paper.get('hallucination_score'))}",
        f"Generated (UTC):    {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        "=" * 60,
        "",
        "COMPREHENSIVE SUMMARY",
        "-" * 40,
        str(paper.get("refined_summary") or "No summary available."),
        "",
        "EXTRACTED ENTITIES",
        "-" * 40,
        f"Models:   {', '.join(entities.get('models') or []) or 'None'}",
        f"Datasets: {', '.join(entities.get('datasets') or []) or 'None'}",
        f"Metrics:  {', '.join(entities.get('metrics') or []) or 'None'}",
        f"Methods:  {', '.join(entities.get('methods') or []) or 'None'}",
        f"Tasks:    {', '.join(entities.get('tasks') or []) or 'None'}",
    ]
    return "\n".join(lines)


def build_lit_review_txt(lit: dict[str, Any]) -> str:
    themes = lit.get("themes") or []
    themes_text = " · ".join(str(t if isinstance(t, str) else t.get("gap", t)) for t in themes)
    return "\n".join(
        [
            "PAPERLOOM LITERATURE REVIEW",
            "=" * 60,
            f"Overall Quality: {float(lit.get('overall_quality') or 0.0):.1f}/10",
            f"Themes: {themes_text}",
            "-" * 40,
            normalize_review_text(str(lit.get("review_text") or "")),
            "",
            "RESEARCH GAPS SUMMARY",
            "-" * 40,
            str(lit.get("research_gaps_summary") or ""),
            "",
            "FUTURE DIRECTIONS",
            "-" * 40,
            str(lit.get("future_directions") or ""),
        ]
    )


def build_comparison_csv(comp: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    table = comp.get("comparison_table") or {}
    headers = table.get("headers") or []
    if headers:
        writer.writerow([_safe_csv_cell(h) for h in headers])
    for row in table.get("rows") or []:
        writer.writerow([_safe_csv_cell(c) for c in row])
    return buf.getvalue()


def build_evolution_csv(curve: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "order",
            "year",
            "paper",
            "nodes",
            "edges",
            "gaps",
            "gaps_closed",
            "gaps_opened",
            "velocity",
        ]
    )
    for pt in curve:
        writer.writerow(
            [
                _safe_csv_cell(pt.get("order", 0)),
                _safe_csv_cell(pt.get("year", 0)),
                _safe_csv_cell(pt.get("paper_label", "")),
                _safe_csv_cell(pt.get("nodes", 0)),
                _safe_csv_cell(pt.get("edges", 0)),
                _safe_csv_cell(pt.get("gaps", 0)),
                _safe_csv_cell(pt.get("gaps_closed", 0)),
                _safe_csv_cell(pt.get("gaps_opened", 0)),
                _safe_csv_cell(pt.get("velocity", 0.0)),
            ]
        )
    return buf.getvalue()


def build_graph_json(papers: list[dict[str, Any]]) -> dict[str, Any]:
    nodes_map: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    for paper in papers:
        pid = str(paper.get("paper_id") or "")
        for t in paper.get("triples") or []:
            s = str(t.get("subject", "")).strip()
            r = str(t.get("relation", "")).strip() or "RELATED_TO"
            o = str(t.get("object", "")).strip()
            if not s or not o:
                continue
            nodes_map.setdefault(s, {"id": s, "label": s, "type": "Entity"})
            nodes_map.setdefault(o, {"id": o, "label": o, "type": "Entity"})
            edges.append(
                {
                    "source": s,
                    "target": o,
                    "relation": r,
                    "paper_id": pid,
                    "confidence": float(t.get("confidence", 1.0)),
                }
            )
    return {"nodes": list(nodes_map.values()), "edges": edges}


def build_graphml(papers: list[dict[str, Any]]) -> str:
    graph = build_graph_json(papers)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="d0" for="edge" attr.name="relation" attr.type="string"/>',
        '  <key id="d1" for="edge" attr.name="confidence" attr.type="double"/>',
        '  <graph id="PaperLoomKG" edgedefault="directed">',
    ]
    for node in graph["nodes"]:
        nid = xml_escape(strip_xml_control_chars(node["id"]), {'"': "&quot;"})
        lines.append(f'    <node id="{nid}"/>')
    for idx, e in enumerate(graph["edges"]):
        src = xml_escape(strip_xml_control_chars(e["source"]), {'"': "&quot;"})
        dst = xml_escape(strip_xml_control_chars(e["target"]), {'"': "&quot;"})
        rel = xml_escape(strip_xml_control_chars(e["relation"]))
        lines.append(
            f'    <edge id="e{idx}" source="{src}" target="{dst}">'
            f'<data key="d0">{rel}</data>'
            f'<data key="d1">{float(e["confidence"]):.4f}</data>'
            f"</edge>"
        )
    lines.extend(["  </graph>", "</graphml>"])
    return "\n".join(lines)


def build_metadata_json(analysis: dict[str, Any]) -> str:
    papers = analysis.get("papers") or []
    meta = {
        "generated_at": datetime.now(UTC).isoformat(),
        "export_version": _EXPORT_FORMAT_VERSION,
        "papers": [
            {
                "paper_id": paper.get("paper_id"),
                "filename": clean_paper_title(str(paper.get("filename") or "paper")),
                "paper_year": paper.get("paper_year"),
                "parser_used": paper.get("parser_used"),
                "quality_score": paper.get("quality_score"),
                "faithfulness_score": paper.get("faithfulness_score"),
                "hallucination_score": paper.get("hallucination_score"),
                "summary_sentence_support": paper.get("summary_sentence_support") or [],
            }
            for paper in papers
        ],
    }
    return json.dumps(meta, indent=2)


def build_export_artifact(analysis: dict[str, Any], fmt: str) -> tuple[bytes, str, str]:
    """Return `(content_bytes, media_type, filename)` for the requested export format."""
    papers = analysis.get("papers") or []
    comp = analysis.get("comparison") or {}
    lit = analysis.get("literature_review") or {}
    curve = (analysis.get("evolution") or {}).get("curve") or []
    stem = _safe_export_stem(
        str(papers[0].get("filename") or "paperloom") if papers else "paperloom",
        fallback="paperloom",
        max_len=48,
    )
    stamp = datetime.now(UTC).strftime("%Y%m%d")

    fmt_l = fmt.strip().lower()
    if fmt_l == "bibtex":
        return build_bibtex(papers).encode("utf-8"), "application/x-bibtex", f"{stem}_{stamp}.bib"
    if fmt_l == "ris":
        return (
            build_ris(papers).encode("utf-8"),
            "application/x-research-info-systems",
            f"{stem}_{stamp}.ris",
        )
    if fmt_l == "markdown":
        return (
            build_lit_review_markdown(lit).encode("utf-8"),
            "text/markdown",
            f"{stem}_review_{stamp}.md",
        )
    if fmt_l == "docx":
        return (
            build_lit_review_docx(lit),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            f"{stem}_review_{stamp}.docx",
        )
    if fmt_l == "latex":
        return (
            build_lit_review_latex(lit, bib_stem="references").encode("utf-8"),
            "application/x-tex",
            f"{stem}_review_{stamp}.tex",
        )
    if fmt_l == "graphml":
        return (
            build_graphml(papers).encode("utf-8"),
            "application/graphml+xml",
            f"{stem}_graph_{stamp}.graphml",
        )
    if fmt_l == "json":
        return (
            json.dumps(analysis, indent=2, default=str).encode("utf-8"),
            "application/json",
            f"{stem}_analysis_{stamp}.json",
        )
    if fmt_l == "zip":
        buf = io.BytesIO()
        files_written: list[str] = []
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:

            def _write(arc: str, data: str | bytes) -> None:
                zf.writestr(arc, data)
                files_written.append(arc)

            for i, p in enumerate(papers, start=1):
                p_name = _safe_export_stem(
                    str(p.get("filename") or f"paper_{i}"),
                    fallback=f"paper_{i}",
                    max_len=40,
                )
                _write(f"summaries/{i:02d}_{p_name}.txt", build_summary_txt(p))
            _write("references.bib", build_bibtex(papers))
            _write("references.ris", build_ris(papers))
            _write("graph.json", json.dumps(build_graph_json(papers), indent=2))
            _write("graph.graphml", build_graphml(papers))
            if comp:
                _write("comparison.csv", build_comparison_csv(comp))
            if curve:
                _write("evolution.csv", build_evolution_csv(curve))
            if lit:
                _write("literature_review.txt", build_lit_review_txt(lit))
                _write("literature_review.md", build_lit_review_markdown(lit))
                _write("literature_review.tex", build_lit_review_latex(lit, bib_stem="references"))
                _write("literature_review.docx", build_lit_review_docx(lit))
            _write("metadata.json", build_metadata_json(analysis))
            zf.writestr(
                "manifest.json",
                json.dumps(
                    {
                        "format_version": _EXPORT_FORMAT_VERSION,
                        "brand": "PaperLoom",
                        "generated_at": datetime.now(UTC).isoformat(),
                        "paper_count": len(papers),
                        "files": sorted(files_written) + ["manifest.json"],
                    },
                    indent=2,
                ),
            )
        return buf.getvalue(), "application/zip", f"paperloom_{stem}_{stamp}.zip"
    raise ValueError(f"Unsupported export format: {fmt}")


def _cap_bibliography_item(item: dict[str, Any]) -> dict[str, Any]:
    capped = dict(item)
    for field in ("title", "venue", "url", "doi"):
        if field in capped and capped[field] is not None:
            capped[field] = str(capped[field])[:500]
    if "arxiv_id" in capped and capped["arxiv_id"] is not None:
        capped["arxiv_id"] = str(capped["arxiv_id"])[:64]
    if "year" in capped and capped["year"] is not None:
        yr = capped["year"]
        if isinstance(yr, bool) or not isinstance(yr, int):
            capped["year"] = str(yr)[:16]
    if "authors" in capped:
        capped["authors"] = [str(a)[:200] for a in (capped.get("authors") or [])[:50]]
    return capped


def parse_bibliography_import(filename: str, content: str) -> list[dict[str, Any]]:
    """Parse uploaded local BibTeX or CSV bibliography text with length caps."""
    lower = (filename or "").lower()
    raw_items = (
        parse_zotero_csv(content) if lower.endswith(".csv") else parse_zotero_bibtex(content)
    )
    return [_cap_bibliography_item(item) for item in raw_items]
