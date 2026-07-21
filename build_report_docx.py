"""
Render Milestone3_Report.md to a DOCX file with the comparison plots
embedded inline. The script is intentionally simple: it walks the
markdown line-by-line, mapping headings, paragraphs, tables and plain
images to python-docx primitives. We use it only for our own report so
the parser does not need to be a full-featured Markdown engine.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt


PROJECT = Path(__file__).resolve().parent
REPORT_MD = PROJECT / "Milestone3_Report.md"
REPORT_DOCX = PROJECT / "Milestone3_Report.docx"

PLOTS_DIR = PROJECT / "runs" / "plots"
DEPTH4_DIR = PROJECT / "runs" / "depth_4"


def add_table_from_markdown(doc, header_cells, rows):
    """Create a docx table from parsed markdown header + rows."""
    table = doc.add_table(rows=1 + len(rows), cols=len(header_cells))
    table.style = "Light List Accent 1"

    hdr_cells = table.rows[0].cells
    for i, name in enumerate(header_cells):
        hdr_cells[i].text = name

    for r_idx, row in enumerate(rows, start=1):
        for c_idx, value in enumerate(row):
            table.rows[r_idx].cells[c_idx].text = value


def parse_markdown(md_text: str):
    """Yield ('h1'|'h2'|'h3'|'p'|'table', payload) tuples in order."""
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("---"):
            yield ("hr", None)
            i += 1
            continue

        if stripped.startswith("# "):
            yield ("h1", stripped[2:].strip())
            i += 1
            continue
        if stripped.startswith("## "):
            yield ("h2", stripped[3:].strip())
            i += 1
            continue
        if stripped.startswith("### "):
            yield ("h3", stripped[4:].strip())
            i += 1
            continue

        # Markdown table block: header row then `| --- |` then data rows.
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(
            r"^\|[\s\-:|]+\|\s*$", lines[i + 1].strip()
        ):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append(
                    [c.strip() for c in lines[j].strip().strip("|").split("|")]
                )
                j += 1
            yield ("table", (headers, rows))
            i = j
            continue

        # Skip code fences entirely.
        if stripped.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            i = j + 1
            continue

        # Bullet list line.
        if stripped.startswith("* "):
            yield ("bullet", stripped[2:].strip())
            i += 1
            continue

        # Plain paragraph (collapse contiguous lines).
        para = [stripped]
        j = i + 1
        while j < len(lines) and lines[j].strip() and not lines[j].lstrip().startswith(
            ("#", "|", "*", "-", "```")
        ):
            para.append(lines[j].strip())
            j += 1
        yield ("p", " ".join(para))
        i = j


def strip_inline_md(text: str) -> str:
    """Drop the few inline markdown markers that appear in the report."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)  # bold
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text


def add_image_safe(doc, path: Path, caption: str, width: float = 6.0) -> None:
    if not path.exists():
        return
    doc.add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph()
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(10)


def main() -> None:
    md_text = REPORT_MD.read_text(encoding="utf-8")
    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    for kind, payload in parse_markdown(md_text):
        if kind == "h1":
            doc.add_heading(strip_inline_md(payload), level=1)
        elif kind == "h2":
            doc.add_heading(strip_inline_md(payload), level=2)
        elif kind == "h3":
            doc.add_heading(strip_inline_md(payload), level=3)
        elif kind == "p":
            doc.add_paragraph(strip_inline_md(payload))
        elif kind == "bullet":
            doc.add_paragraph(strip_inline_md(payload), style="List Bullet")
        elif kind == "hr":
            doc.add_paragraph("")
        elif kind == "table":
            headers, rows = payload
            cleaned_rows = [[strip_inline_md(c) for c in r] for r in rows]
            add_table_from_markdown(doc, [strip_inline_md(h) for h in headers], cleaned_rows)
            doc.add_paragraph("")

        # After section 3.2/3.3/3.4, embed the comparison plot it describes.
        if kind == "h3" and payload.startswith("3.2"):
            add_image_safe(
                doc,
                PLOTS_DIR / "compare_lr.png",
                "Figure 1. Test accuracy across learning rates.",
            )
        elif kind == "h3" and payload.startswith("3.3"):
            add_image_safe(
                doc,
                PLOTS_DIR / "compare_bs.png",
                "Figure 2. Test accuracy across batch sizes.",
            )
        elif kind == "h3" and payload.startswith("3.4"):
            add_image_safe(
                doc,
                PLOTS_DIR / "compare_depth.png",
                "Figure 3. Test accuracy across GCN depths.",
            )
        elif kind == "h3" and payload.startswith("3.5"):
            add_image_safe(
                doc,
                DEPTH4_DIR / "confusion_matrix.png",
                "Figure 4. Confusion matrix of the best run (depth_4).",
            )

    # Add the summary bar chart at the very end.
    add_image_safe(
        doc,
        PLOTS_DIR / "best_acc_bar.png",
        "Figure 5. Best test accuracy per run.",
    )

    doc.save(str(REPORT_DOCX))
    print(f"Wrote {REPORT_DOCX}")


if __name__ == "__main__":
    main()
