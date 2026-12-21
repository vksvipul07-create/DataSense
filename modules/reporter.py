"""
reporter.py — Exports a full professional PDF report
Includes: cover page, executive summary, observations, charts (as images),
          data quality report, actionable suggestions, raw statistics table.
"""

import io
import os
import pandas as pd
import numpy as np
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, Image as RLImage, KeepTogether
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT, TA_JUSTIFY
import plotly.io as pio

# ── Colour scheme ──────────────────────────────────────────────────────────────
BRAND_BLUE = colors.HexColor("#2563EB")
BRAND_DARK = colors.HexColor("#1E293B")
BRAND_GREY = colors.HexColor("#64748B")
BRAND_LIGHT = colors.HexColor("#F8FAFC")
BRAND_GREEN = colors.HexColor("#16A34A")
BRAND_RED = colors.HexColor("#DC2626")
BRAND_AMBER = colors.HexColor("#D97706")
WHITE = colors.white

PAGE_W, PAGE_H = A4
MARGIN = 2 * cm


def _styles():
    base = getSampleStyleSheet()
    custom = {
        "h1": ParagraphStyle("h1", fontSize=26, textColor=BRAND_DARK, fontName="Helvetica-Bold",
                              spaceAfter=8, alignment=TA_CENTER),
        "h2": ParagraphStyle("h2", fontSize=16, textColor=BRAND_BLUE, fontName="Helvetica-Bold",
                              spaceBefore=16, spaceAfter=6),
        "h3": ParagraphStyle("h3", fontSize=12, textColor=BRAND_DARK, fontName="Helvetica-Bold",
                              spaceBefore=10, spaceAfter=4),
        "body": ParagraphStyle("body", fontSize=10, textColor=BRAND_DARK, fontName="Helvetica",
                               spaceAfter=6, leading=14, alignment=TA_JUSTIFY),
        "bullet": ParagraphStyle("bullet", fontSize=10, textColor=BRAND_DARK, fontName="Helvetica",
                                 leftIndent=16, spaceAfter=4, leading=13,
                                 bulletIndent=6, bulletFontName="Helvetica"),
        "caption": ParagraphStyle("caption", fontSize=8, textColor=BRAND_GREY, fontName="Helvetica",
                                  alignment=TA_CENTER, spaceAfter=4),
        "small": ParagraphStyle("small", fontSize=8, textColor=BRAND_GREY, fontName="Helvetica",
                                spaceAfter=3),
        "tag_high": ParagraphStyle("tag_high", fontSize=9, textColor=WHITE, fontName="Helvetica-Bold",
                                   backColor=BRAND_RED),
        "tag_med": ParagraphStyle("tag_med", fontSize=9, textColor=WHITE, fontName="Helvetica-Bold",
                                  backColor=BRAND_AMBER),
        "tag_low": ParagraphStyle("tag_low", fontSize=9, textColor=WHITE, fontName="Helvetica-Bold",
                                  backColor=BRAND_GREEN),
        "subtitle": ParagraphStyle("subtitle", fontSize=13, textColor=BRAND_GREY,
                                   fontName="Helvetica", alignment=TA_CENTER, spaceAfter=4),
        "coverdate": ParagraphStyle("coverdate", fontSize=10, textColor=BRAND_GREY,
                                    fontName="Helvetica", alignment=TA_CENTER),
    }
    return custom


def _chart_to_image(fig, width_cm=16, height_cm=9) -> RLImage or None:
    """Convert a Plotly figure to a ReportLab Image."""
    try:
        img_bytes = pio.to_image(fig, format="png", width=int(width_cm * 37.8),
                                  height=int(height_cm * 37.8), scale=2)
        return RLImage(io.BytesIO(img_bytes), width=width_cm * cm, height=height_cm * cm)
    except Exception:
        return None


def _priority_colour(suggestion_text: str):
    text_upper = suggestion_text.upper()
    if "[HIGH]" in text_upper:
        return BRAND_RED
    elif "[MEDIUM]" in text_upper:
        return BRAND_AMBER
    return BRAND_GREEN


def _stats_table(analysis_results: dict, styles: dict):
    """Build a stats summary table for all numeric columns."""
    numeric = analysis_results.get("numeric_analysis", {})
    if not numeric:
        return []

    headers = ["Column", "Mean", "Median", "Std Dev", "Min", "Max", "Distribution"]
    rows = [headers]

    for col, s in numeric.items():
        def fmt(v):
            if isinstance(v, float):
                if abs(v) >= 1_000_000:
                    return f"{v/1_000_000:.2f}M"
                if abs(v) >= 1_000:
                    return f"{v:,.0f}"
                return f"{v:.2f}"
            return str(v)

        rows.append([
            col,
            fmt(s.get("mean", "N/A")),
            fmt(s.get("median", "N/A")),
            fmt(s.get("std", "N/A")),
            fmt(s.get("min", "N/A")),
            fmt(s.get("max", "N/A")),
            s.get("distribution", "")[:40],
        ])

    col_widths = [3.5*cm, 2*cm, 2*cm, 2*cm, 2*cm, 2*cm, 4.5*cm]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        # Header row
        ("BACKGROUND", (0, 0), (-1, 0), BRAND_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        # Data rows
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, BRAND_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ALIGN", (-1, 0), (-1, -1), "LEFT"),
        ("TOPPADDING", (0, 1), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return [t]


def generate_pdf(
    df: pd.DataFrame,
    analysis_results: dict,
    summary: dict,
    charts: list,
    clean_report: list,
    filename: str,
    output_path: str,
) -> str:
    """
    Main export function.
    Returns the path to the saved PDF.
    """
    styles = _styles()
    story = []
    overview = analysis_results.get("overview", {})
    now = datetime.now().strftime("%d %B %Y, %H:%M")

    # ── COVER PAGE ─────────────────────────────────────────────────────────────
    story.append(Spacer(1, 3 * cm))
    story.append(Paragraph("DataSense", styles["h1"]))
    story.append(Paragraph("Automated Data Analysis Report", styles["subtitle"]))
    story.append(Spacer(1, 0.5 * cm))
    story.append(HRFlowable(width="80%", thickness=2, color=BRAND_BLUE, hAlign="CENTER"))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(f"File: {filename}", styles["subtitle"]))
    story.append(Paragraph(f"Generated: {now}", styles["coverdate"]))
    story.append(Spacer(1, 1 * cm))

    # Cover stats grid
    cover_stats = [
        ["Rows", f"{overview.get('rows', '?'):,}"],
        ["Columns", str(overview.get("columns", "?"))],
        ["Numeric Fields", str(overview.get("numeric_columns", "?"))],
        ["Categorical Fields", str(overview.get("categorical_columns", "?"))],
        ["Charts Generated", str(len(charts))],
    ]
    cover_table_data = [cover_stats[i:i+2] for i in range(0, len(cover_stats), 2)]

    for pair in cover_table_data:
        row = []
        for label, value in pair:
            row.extend([label, value])
        if len(row) < 4:
            row.extend(["", ""])

    flat_data = []
    for label, value in cover_stats:
        flat_data.append([label, value])

    ct = Table(flat_data, colWidths=[5*cm, 5*cm])
    ct.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), BRAND_LIGHT),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(KeepTogether([ct]))
    story.append(PageBreak())

    # ── EXECUTIVE SUMMARY ──────────────────────────────────────────────────────
    story.append(Paragraph("Executive Summary", styles["h2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE))
    story.append(Spacer(1, 0.3 * cm))
    exec_text = summary.get("executive_summary", "No summary available.")
    story.append(Paragraph(exec_text, styles["body"]))

    powered = "✓ AI-Powered (Mistral via Ollama)" if summary.get("ai_powered") else "✓ Rule-Based Analysis"
    story.append(Paragraph(powered, styles["small"]))
    story.append(Spacer(1, 0.5 * cm))

    # ── DATA QUALITY ───────────────────────────────────────────────────────────
    story.append(Paragraph("Data Quality Assessment", styles["h2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(summary.get("data_quality", ""), styles["body"]))

    if clean_report:
        story.append(Spacer(1, 0.3 * cm))
        story.append(Paragraph("Cleaning Actions Taken:", styles["h3"]))
        for item in clean_report:
            story.append(Paragraph(f"• {item}", styles["bullet"]))
    story.append(Spacer(1, 0.5 * cm))

    # ── KEY OBSERVATIONS ───────────────────────────────────────────────────────
    story.append(Paragraph("Key Observations", styles["h2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE))
    story.append(Spacer(1, 0.3 * cm))

    for obs in summary.get("key_observations", []):
        story.append(Paragraph(f"• {obs}", styles["bullet"]))
    story.append(Spacer(1, 0.5 * cm))

    # ── ACTIONABLE SUGGESTIONS ─────────────────────────────────────────────────
    story.append(Paragraph("Actionable Suggestions", styles["h2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE))
    story.append(Spacer(1, 0.3 * cm))

    for suggestion in summary.get("suggestions", []):
        priority_color = _priority_colour(suggestion)
        # Clean the suggestion text
        clean_sug = suggestion.replace("[HIGH]", "").replace("[MEDIUM]", "").replace("[LOW]", "").strip()
        clean_sug = clean_sug.lstrip("0123456789. ")

        if "[HIGH]" in suggestion.upper():
            tag = "● HIGH"
            tag_style = ParagraphStyle("tg", fontSize=8, textColor=BRAND_RED, fontName="Helvetica-Bold")
        elif "[MEDIUM]" in suggestion.upper():
            tag = "● MEDIUM"
            tag_style = ParagraphStyle("tg", fontSize=8, textColor=BRAND_AMBER, fontName="Helvetica-Bold")
        else:
            tag = "● LOW"
            tag_style = ParagraphStyle("tg", fontSize=8, textColor=BRAND_GREEN, fontName="Helvetica-Bold")

        story.append(KeepTogether([
            Paragraph(tag, tag_style),
            Paragraph(clean_sug, styles["bullet"]),
            Spacer(1, 0.2 * cm),
        ]))

    story.append(Spacer(1, 0.5 * cm))

    # ── FURTHER INVESTIGATION ─────────────────────────────────────────────────
    further = summary.get("further_investigation", [])
    if further:
        story.append(Paragraph("What to Investigate Further", styles["h2"]))
        story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE))
        story.append(Spacer(1, 0.3 * cm))
        for item in further:
            story.append(Paragraph(f"→ {item}", styles["bullet"]))
        story.append(Spacer(1, 0.5 * cm))

    # ── STATISTICAL SUMMARY TABLE ─────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Statistical Summary", styles["h2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE))
    story.append(Spacer(1, 0.3 * cm))
    story.extend(_stats_table(analysis_results, styles))

    # ── CHARTS ────────────────────────────────────────────────────────────────
    if charts:
        story.append(PageBreak())
        story.append(Paragraph("Visualisations", styles["h2"]))
        story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE))
        story.append(Spacer(1, 0.3 * cm))

        for chart in charts:
            img = _chart_to_image(chart["figure"], width_cm=16, height_cm=8.5)
            if img:
                caption = chart.get("insight", "")
                block = [
                    Spacer(1, 0.3 * cm),
                    img,
                ]
                if caption:
                    block.append(Paragraph(caption, styles["caption"]))
                block.append(Spacer(1, 0.4 * cm))
                story.append(KeepTogether(block))

    # ── FOOTER builder ────────────────────────────────────────────────────────
    def add_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(BRAND_GREY)
        canvas.drawString(MARGIN, 1 * cm, f"DataSense Report — {filename}")
        canvas.drawRightString(PAGE_W - MARGIN, 1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    # ── BUILD PDF ─────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=1.5 * cm,
    )
    doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
    return output_path
