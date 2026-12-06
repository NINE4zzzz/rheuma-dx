"""Render docs/report.md into docs/report.pdf with ReportLab (no pandoc needed).

Supports the Markdown subset used by the report: headings, paragraphs, bullet
and numbered lists, pipe tables, fenced code blocks and images.

Usage::

    python scripts/build_report.py
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SOURCE = DOCS / "report.md"
TARGET = DOCS / "report.pdf"

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVuSans", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSans-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSansMono", str(FONT_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily(
    "DejaVuSans", normal="DejaVuSans", bold="DejaVuSans-Bold", italic="DejaVuSans-Oblique"
)

ACCENT = colors.HexColor("#1f4e79")
MUTED = colors.HexColor("#555555")


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    common = {"fontName": "DejaVuSans", "wordWrap": "CJK"}
    return {
        "title": ParagraphStyle(
            "TitleX", parent=base["Title"], fontName="DejaVuSans-Bold", fontSize=20, leading=25,
            textColor=ACCENT, alignment=TA_CENTER, spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "SubtitleX", fontName="DejaVuSans-Oblique", fontSize=10.5, leading=14,
            textColor=MUTED, alignment=TA_CENTER, spaceAfter=18,
        ),
        "h1": ParagraphStyle(
            "H1X", fontName="DejaVuSans-Bold", fontSize=15, leading=19, textColor=ACCENT,
            spaceBefore=14, spaceAfter=7, **common,
        ),
        "h2": ParagraphStyle(
            "H2X", fontName="DejaVuSans-Bold", fontSize=12, leading=16, textColor=ACCENT,
            spaceBefore=10, spaceAfter=5, **common,
        ),
        "h3": ParagraphStyle(
            "H3X", fontName="DejaVuSans-Bold", fontSize=10.5, leading=14, textColor=colors.black,
            spaceBefore=8, spaceAfter=4, **common,
        ),
        "body": ParagraphStyle(
            "BodyX", fontName="DejaVuSans", fontSize=8.9, leading=12.6, alignment=TA_JUSTIFY,
            spaceAfter=5, **common,
        ),
        "bullet": ParagraphStyle(
            "BulletX", fontName="DejaVuSans", fontSize=8.9, leading=12.4, leftIndent=12,
            bulletIndent=3, spaceAfter=2, **common,
        ),
        "caption": ParagraphStyle(
            "CaptionX", fontName="DejaVuSans-Oblique", fontSize=7.8, leading=10,
            textColor=MUTED, alignment=TA_CENTER, spaceAfter=8, **common,
        ),
        "code": ParagraphStyle(
            "CodeX", fontName="DejaVuSansMono", fontSize=7.2, leading=9.2,
            backColor=colors.HexColor("#f4f6f8"), borderColor=colors.HexColor("#d0d7de"),
            borderWidth=0.5, borderPadding=5, spaceAfter=7,
        ),
    }


def inline(text: str) -> str:
    """Convert inline Markdown to ReportLab's mini-HTML."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r'<font face="DejaVuSansMono" color="#b03a2e">\1</font>', text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1", text)
    return text


def parse_table(lines: list[str]) -> Table:
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        rows.append(cells)
    header, body = rows[0], rows[1:]
    n_cols = len(header)
    body = [(r + [""] * n_cols)[:n_cols] for r in body]
    cell_style = ParagraphStyle(
        "CellX", fontName="DejaVuSans", fontSize=7.4, leading=9.6, wordWrap="CJK"
    )
    header_style = ParagraphStyle(
        "HeaderX", fontName="DejaVuSans-Bold", fontSize=7.4, leading=9.6, textColor=colors.white,
        wordWrap="CJK",
    )
    data = [[Paragraph(inline(c), header_style) for c in header]]
    data += [[Paragraph(inline(c), cell_style) for c in row] for row in body]
    width = 17.2 * cm
    col_widths = [width / n_cols] * n_cols
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa7b4")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def build_flowables(markdown_text: str, base_dir: Path, style_map: dict) -> list:
    lines = markdown_text.splitlines()
    flowables: list = []
    i = 0
    first_title = True
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            flowables.append(Preformatted("\n".join(code_lines), style_map["code"]))
            continue

        if stripped.startswith("!["):
            match = re.match(r"!\[(.*?)\]\((.+?)\)", stripped)
            if match:
                alt, rel = match.groups()
                image_path = (base_dir / rel).resolve()
                if image_path.exists():
                    from reportlab.lib.utils import ImageReader

                    iw, ih = ImageReader(str(image_path)).getSize()
                    width = min(17.0 * cm, iw * 72 / 96)
                    height = width * ih / iw
                    max_height = 20 * cm
                    if height > max_height:
                        height = max_height
                        width = height * iw / ih
                    flowables.append(Image(str(image_path), width=width, height=height))
                    if alt:
                        flowables.append(Paragraph(inline(alt), style_map["caption"]))
            i += 1
            continue

        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            flowables.append(parse_table(table_lines))
            flowables.append(Spacer(1, 6))
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            key = "title" if (level == 1 and first_title) else f"h{min(level, 3)}"
            if level == 1:
                first_title = False
            flowables.append(Paragraph(inline(text), style_map[key]))
            i += 1
            continue

        if stripped.startswith(">"):
            text = stripped.lstrip("> ").strip()
            flowables.append(Paragraph(inline(text), style_map["subtitle"]))
            i += 1
            continue

        if stripped in {"---", "***", "___"}:
            flowables.append(PageBreak())
            i += 1
            continue

        if re.match(r"^[-*] ", stripped) or re.match(r"^\d+\.\s", stripped):
            ordered = bool(re.match(r"^\d+\.\s", stripped))
            items = []
            while i < len(lines):
                current = lines[i].strip()
                if re.match(r"^[-*] ", current):
                    items.append(ListItem(Paragraph(inline(current[2:]), style_map["bullet"]), leftIndent=12))
                elif re.match(r"^\d+\.\s", current):
                    items.append(ListItem(Paragraph(inline(re.sub(r"^\d+\.\s", "", current)), style_map["bullet"]), leftIndent=12))
                elif current and not current.startswith("#") and not current.startswith("|") and items:
                    # continuation line of the previous bullet
                    prev = items[-1]._flowables[0]
                    items[-1] = ListItem(
                        Paragraph(prev.text + " " + inline(current), style_map["bullet"]), leftIndent=12
                    )
                else:
                    break
                i += 1
            flowables.append(
                ListFlowable(
                    items,
                    bulletType="1" if ordered else "bullet",
                    start=1,
                    leftIndent=14,
                    bulletFontName="DejaVuSans",
                    bulletFontSize=8,
                )
            )
            flowables.append(Spacer(1, 4))
            continue

        if not stripped:
            i += 1
            continue

        paragraph = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt or nxt.startswith(("#", "|", "-", "*", ">", "![", "```")) or re.match(r"^\d+\.\s", nxt):
                break
            paragraph.append(nxt)
            i += 1
        flowables.append(Paragraph(inline(" ".join(paragraph)), style_map["body"]))
    return flowables


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("DejaVuSans", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.1 * cm, "rheuma-dx - итоговый проект аттестации")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {doc.page}")
    canvas.restoreState()


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"Missing {SOURCE}")
    style_map = styles()
    doc = SimpleDocTemplate(
        str(TARGET),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="rheuma-dx - итоговый отчёт",
        author="AI Architect Certification Project",
    )
    flowables = build_flowables(SOURCE.read_text(encoding="utf-8"), SOURCE.parent, style_map)
    doc.build(flowables, onFirstPage=footer, onLaterPages=footer)
    try:
        from pypdf import PdfReader

        pages = len(PdfReader(str(TARGET)).pages)
        print(f"Saved {TARGET} ({pages} pages)")
    except Exception:  # noqa: BLE001
        print(f"Saved {TARGET}")


if __name__ == "__main__":
    main()
