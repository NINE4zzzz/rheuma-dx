"""Render docs/presentation.md into PPTX (python-pptx) and PDF (ReportLab).

Each slide is separated by a ``---`` line and starts with ``## Title``.
Bullets start with ``-``; images use ``![alt](path)``; ``> note`` lines are
stored as speaker notes in the PPTX.

Usage::

    python scripts/build_slides.py
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as PdfImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SOURCE = DOCS / "presentation.md"
PPTX_TARGET = DOCS / "presentation.pptx"
PDF_TARGET = DOCS / "presentation.pdf"

SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)
NAVY = RGBColor(0x1F, 0x4E, 0x79)
LIGHT = RGBColor(0xF2, 0xF6, 0xFA)
GREY = RGBColor(0x44, 0x4B, 0x54)

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVuSans", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))


def parse_slides(markdown_text: str) -> list[dict]:
    """Split the deck into slides with title, bullets, images and notes."""
    chunks = re.split(r"^\s*---\s*$", markdown_text, flags=re.MULTILINE)
    slides = []
    for chunk in chunks:
        lines = chunk.strip().splitlines()
        if not lines:
            continue
        slide = {"title": "", "bullets": [], "images": [], "notes": []}
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("## "):
                slide["title"] = stripped[3:].strip()
            elif stripped.startswith("# ") and not slide["title"]:
                slide["title"] = stripped[2:].strip()
            elif stripped.startswith("- "):
                slide["bullets"].append(stripped[2:].strip())
            elif stripped.startswith("> "):
                slide["notes"].append(stripped[2:].strip())
            elif stripped.startswith("!["):
                match = re.match(r"!\[(.*?)\]\((.+?)\)", stripped)
                if match:
                    slide["images"].append({"alt": match.group(1), "path": match.group(2)})
            elif stripped and not stripped.startswith(("#", ">", "![")):
                slide["bullets"].append(stripped)
        if slide["title"] or slide["bullets"] or slide["images"]:
            slides.append(slide)
    return slides


def clean(text: str) -> str:
    """Strip inline markdown markers for slide text."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    text = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1", text)
    return text


def build_pptx(slides: list[dict]) -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    for index, slide in enumerate(slides):
        layout = prs.slide_layouts[6] if index else prs.slide_layouts[0]
        s = prs.slides.add_slide(layout)
        if index == 0 and s.shapes.title is not None:
            s.shapes.title.text = clean(slide["title"])
            if s.placeholders[1] is not None and slide["bullets"]:
                s.placeholders[1].text = "\n".join(clean(b) for b in slide["bullets"][:2])
            continue

        background = s.background.fill
        background.solid()
        background.fore_color.rgb = LIGHT
        bar = s.shapes.add_shape(1, 0, 0, SLIDE_W, Inches(1.05))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()

        title_box = s.shapes.add_textbox(Inches(0.45), Inches(0.18), SLIDE_W - Inches(0.9), Inches(0.75))
        frame = title_box.text_frame
        frame.text = clean(slide["title"])
        frame.paragraphs[0].font.size = Pt(28)
        frame.paragraphs[0].font.bold = True
        frame.paragraphs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        frame.paragraphs[0].font.name = "Segoe UI"

        has_image = bool(slide["images"])
        text_width = Inches(6.1) if has_image else SLIDE_W - Inches(1.1)
        body = s.shapes.add_textbox(Inches(0.55), Inches(1.35), text_width, SLIDE_H - Inches(1.8))
        tf = body.text_frame
        tf.word_wrap = True
        for bullet_index, bullet in enumerate(slide["bullets"]):
            paragraph = tf.paragraphs[0] if bullet_index == 0 else tf.add_paragraph()
            paragraph.text = "•  " + clean(bullet)
            paragraph.font.size = Pt(17)
            paragraph.font.color.rgb = GREY
            paragraph.font.name = "Segoe UI"
            paragraph.space_after = Pt(10)

        if has_image:
            image_path = (DOCS / slide["images"][0]["path"]).resolve()
            if image_path.exists():
                left = Inches(6.95)
                max_w, max_h = SLIDE_W - left - Inches(0.35), SLIDE_H - Inches(1.55)
                pic = s.shapes.add_picture(str(image_path), left, Inches(1.3), width=max_w)
                if pic.height > max_h:
                    ratio = max_h / pic.height
                    pic.width, pic.height = Emu(int(pic.width * ratio)), Emu(int(pic.height * ratio))

        if slide["notes"]:
            s.notes_slide.notes_text_frame.text = "\n".join(clean(n) for n in slide["notes"])

    prs.save(str(PPTX_TARGET))
    print(f"Saved {PPTX_TARGET} ({len(slides)} slides)")


def build_pdf(slides: list[dict]) -> None:
    page = landscape((13.333 * cm * 2.83 / 2.83, 7.5 * cm * 2.83 / 2.83))  # 16:9-ish landscape
    page = (13.333 * 72, 7.5 * 72)
    title_style = ParagraphStyle(
        "SlideTitle", fontName="DejaVuSans-Bold", fontSize=18, leading=22,
        textColor=colors.white, backColor=colors.HexColor("#1f4e79"), borderPadding=6,
        spaceAfter=8,
    )
    bullet_style = ParagraphStyle(
        "SlideBullet", fontName="DejaVuSans", fontSize=10.2, leading=13.2, leftIndent=8,
        bulletIndent=0, spaceAfter=3.5, textColor=colors.HexColor("#333333"),
    )
    doc = SimpleDocTemplate(
        str(PDF_TARGET), pagesize=page, leftMargin=1.2 * cm, rightMargin=1.2 * cm,
        topMargin=1.0 * cm, bottomMargin=1.0 * cm,
    )
    story = []
    for index, slide in enumerate(slides):
        story.append(Paragraph(clean(slide["title"]), title_style))
        for bullet in slide["bullets"]:
            story.append(Paragraph("• " + clean(bullet), bullet_style))
        if slide["images"]:
            image_path = (DOCS / slide["images"][0]["path"]).resolve()
            if image_path.exists():
                from reportlab.lib.utils import ImageReader

                iw, ih = ImageReader(str(image_path)).getSize()
                width = min(page[0] - 3 * cm, iw * 72 / 96)
                height = width * ih / iw
                # Leave room for the title and wrapped bullets: slides must fit on one page.
                max_height = min(page[1] - 5.5 * cm, 240)
                if height > max_height:
                    height = max_height
                    width = height * iw / ih
                story.append(Spacer(1, 4))
                story.append(PdfImage(str(image_path), width=width, height=height))
        if index < len(slides) - 1:
            story.append(PageBreak())
    doc.build(story)
    print(f"Saved {PDF_TARGET} ({len(slides)} slides)")


def main() -> None:
    slides = parse_slides(SOURCE.read_text(encoding="utf-8"))
    DOCS.mkdir(parents=True, exist_ok=True)
    build_pptx(slides)
    build_pdf(slides)


if __name__ == "__main__":
    main()
