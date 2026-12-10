"""Server-side PDF report for one prediction (ReportLab)."""
from __future__ import annotations

from io import BytesIO

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ACCENT = colors.HexColor("#0e7490")
MUTED = colors.HexColor("#555555")

FEATURE_LABELS = {
    "en": {
        "age": "Age", "gender": "Sex", "esr": "ESR", "crp": "CRP", "rf": "Rheumatoid factor",
        "anti_ccp": "Anti-CCP", "hla_b27": "HLA-B27", "ana": "ANA", "anti_ro": "Anti-Ro",
        "anti_la": "Anti-La", "anti_dsdna": "Anti-dsDNA", "anti_sm": "Anti-Sm",
        "c3": "Complement C3", "c4": "Complement C4",
    },
    "ru": {
        "age": "Возраст", "gender": "Пол", "esr": "СОЭ", "crp": "СРБ", "rf": "Ревматоидный фактор",
        "anti_ccp": "Анти-ЦЦП", "hla_b27": "HLA-B27", "ana": "АНФ", "anti_ro": "Анти-Ro",
        "anti_la": "Анти-La", "anti_dsdna": "Анти-дцДНК", "anti_sm": "Анти-Sm",
        "c3": "Комплемент C3", "c4": "Комплемент C4",
    },
}

DISEASE_LABELS = {
    "ru": {
        "rheumatoid_arthritis": "Ревматоидный артрит",
        "ankylosing_spondylitis": "Анкилозирующий спондилит",
        "sjogren_syndrome": "Синдром Шёгрена",
        "psoriatic_arthritis": "Псориатический артрит",
        "systemic_lupus_erythematosus": "Системная красная волчанка",
        "reactive_arthritis": "Реактивный артрит",
        "control": "Контрольная группа",
    }
}

UNITS = {
    "age": {"en": "years", "ru": "лет"},
    "esr": {"en": "mm/h", "ru": "мм/ч"},
    "crp": {"en": "mg/L", "ru": "мг/л"},
    "rf": {"en": "IU/mL", "ru": "МЕ/мл"},
    "anti_ccp": {"en": "U/mL", "ru": "Ед/мл"},
    "c3": {"en": "mg/dL", "ru": "мг/дл"},
    "c4": {"en": "mg/dL", "ru": "мг/дл"},
}

LABELS = {
    "en": {
        "title": "rheuma-dx · Diagnostic support report",
        "subtitle": "Differential diagnosis of rheumatic and autoimmune diseases",
        "patient": "Patient",
        "panel": "Laboratory panel",
        "top3": "Top-3 differential",
        "probability": "Probability",
        "diagnosis": "Diagnosis",
        "urgency": "Urgency",
        "urgent": "Needs prompt review",
        "not_urgent": "No urgency flag",
        "conformal": "Conformal set (90% target)",
        "review": "Clinical review recommended",
        "ood": "Input outside the training range",
        "shap": "Top SHAP contributions",
        "feature": "Feature",
        "value": "Value",
        "contribution": "Contribution",
        "meta": "Model version",
        "request": "Request id",
        "disclaimer": (
            "Research prototype. This is a clinical decision-support output, not a diagnosis. "
            "A qualified rheumatologist must verify every result."
        ),
        "positive": "Positive",
        "negative": "Negative",
        "male": "Male",
        "female": "Female",
        "missing": "not tested",
    },
    "ru": {
        "title": "rheuma-dx · Отчёт поддержки диагностики",
        "subtitle": "Дифференциальная диагностика ревматических и аутоиммунных заболеваний",
        "patient": "Пациент",
        "panel": "Лабораторная панель",
        "top3": "Топ-3 дифференциального ряда",
        "probability": "Вероятность",
        "diagnosis": "Диагноз",
        "urgency": "Срочность",
        "urgent": "Требует быстрого внимания",
        "not_urgent": "Флаг срочности не поднят",
        "conformal": "Conformal-набор (цель 90%)",
        "review": "Рекомендуется клиническая проверка",
        "ood": "Значения вне диапазона обучения",
        "shap": "Основные вклады SHAP",
        "feature": "Признак",
        "value": "Значение",
        "contribution": "Вклад",
        "meta": "Версия модели",
        "request": "ID запроса",
        "disclaimer": (
            "Исследовательский прототип. Это результат системы поддержки принятия решений, а не диагноз. "
            "Каждый результат должен проверить квалифицированный ревматолог."
        ),
        "positive": "Положительный",
        "negative": "Отрицательный",
        "male": "Мужской",
        "female": "Женский",
        "missing": "не исследовано",
    },
}


def _fonts() -> tuple[str, str]:
    regular, bold = "Helvetica", "Helvetica-Bold"
    try:
        font_dir = matplotlib.get_data_path() + "/fonts/ttf"
        registered = set(pdfmetrics.getRegisteredFontNames())
        if "RheumaSans" not in registered:
            pdfmetrics.registerFont(TTFont("RheumaSans", f"{font_dir}/DejaVuSans.ttf"))
            pdfmetrics.registerFont(TTFont("RheumaSans-Bold", f"{font_dir}/DejaVuSans-Bold.ttf"))
        regular, bold = "RheumaSans", "RheumaSans-Bold"
    except Exception:  # noqa: BLE001 - fall back to built-in fonts
        pass
    return regular, bold


def _styles() -> dict:
    regular, bold = _fonts()
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("Title", parent=base["Title"], fontName=bold, fontSize=18, leading=22, textColor=ACCENT),
        "subtitle": ParagraphStyle("Sub", parent=base["Normal"], fontName=regular, fontSize=9.5, textColor=MUTED, alignment=TA_CENTER, spaceAfter=12),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontName=bold, fontSize=12, textColor=ACCENT, spaceBefore=10, spaceAfter=4),
        "body": ParagraphStyle("Body", parent=base["Normal"], fontName=regular, fontSize=8.8, leading=12),
        "small": ParagraphStyle("Small", parent=base["Normal"], fontName=regular, fontSize=7.6, leading=10, textColor=MUTED),
        "regular": regular,
        "bold": bold,
    }


def _disease_name(class_id: str, lang: str, fallback: str | None = None) -> str:
    if lang == "ru":
        return DISEASE_LABELS["ru"].get(class_id, fallback or class_id)
    return fallback or class_id.replace("_", " ").title()


def _format_value(patient: dict, key: str, lang: str, labels: dict) -> str:
    value = patient.get(key)
    if value is None or value == "":
        return labels["missing"]
    if key == "gender":
        return labels["male"] if value == "Male" else labels["female"]
    if key in {"hla_b27", "ana", "anti_ro", "anti_la", "anti_dsdna", "anti_sm"}:
        return labels["positive"] if value == "Positive" else labels["negative"]
    unit = UNITS.get(key, {}).get(lang, "")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    text = f"{number:g}"
    return f"{text} {unit}".strip()


def _table(rows: list[list], styles: dict, widths: list[float] | None = None) -> Table:
    table = Table(rows, colWidths=widths, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), styles["bold"]),
                ("FONTNAME", (0, 1), (-1, -1), styles["regular"]),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6f7fa")),
                ("TEXTCOLOR", (0, 0), (-1, 0), ACCENT),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d0d5dd")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def build_prediction_report(
    patient: dict, result: dict, request_id: str, lang: str = "en"
) -> bytes:
    """Render a one-page bilingual PDF for one prediction."""
    lang = "ru" if str(lang).lower().startswith("ru") else "en"
    labels = LABELS[lang]
    feature_labels = FEATURE_LABELS[lang]
    styles = _styles()
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
        topMargin=1.4 * cm, bottomMargin=1.4 * cm,
        title="rheuma-dx report", author="rheuma-dx",
    )
    story = [
        Paragraph(labels["title"], styles["title"]),
        Paragraph(labels["subtitle"], styles["subtitle"]),
    ]

    story.append(Paragraph(labels["patient"], styles["h2"]))
    demographic = [
        [feature_labels["age"], _format_value(patient, "age", lang, labels)],
        [feature_labels["gender"], _format_value(patient, "gender", lang, labels)],
    ]
    story.append(_table(demographic, styles, widths=[4 * cm, 8 * cm]))
    story.append(Spacer(1, 4))

    story.append(Paragraph(labels["panel"], styles["h2"]))
    labs = [["age", "gender"]]
    for key in FEATURE_LABELS["en"]:
        if key not in {"age", "gender"}:
            labs.append([feature_labels[key], _format_value(patient, key, lang, labels)])
    story.append(_table(labs, styles, widths=[4 * cm, 8 * cm]))

    story.append(Paragraph(labels["top3"], styles["h2"]))
    top3 = [[labels["diagnosis"], labels["probability"]]]
    for item in result.get("top3", []):
        top3.append(
            [
                _disease_name(item.get("class_id", ""), lang, item.get("disease")),
                f"{float(item.get('probability', 0)) * 100:.1f}%",
            ]
        )
    story.append(_table(top3, styles, widths=[8 * cm, 4 * cm]))

    story.append(Paragraph(labels["urgency"], styles["h2"]))
    urgency = labels["urgent"] if result.get("urgent") else labels["not_urgent"]
    story.append(Paragraph(urgency, styles["body"]))
    if result.get("urgent_reason"):
        story.append(Paragraph(str(result["urgent_reason"]), styles["small"]))

    story.append(Paragraph(labels["conformal"], styles["h2"]))
    prediction_set = result.get("prediction_set") or []
    story.append(
        Paragraph(
            ", ".join(_disease_name(value, lang) for value in prediction_set) or "—",
            styles["body"],
        )
    )
    notes = []
    if result.get("requires_review"):
        notes.append(labels["review"])
    if result.get("outside_reference_range"):
        notes.append(labels["ood"])
    if notes:
        story.append(Paragraph(" · ".join(notes), styles["body"]))

    story.append(Paragraph(labels["shap"], styles["h2"]))
    shap_rows = [[labels["feature"], labels["value"], labels["contribution"]]]
    for item in result.get("shap_top_features", [])[:6]:
        shap_rows.append(
            [
                feature_labels.get(item.get("feature", ""), item.get("feature", "")),
                "—" if item.get("value") is None else f"{float(item['value']):g}",
                f"{float(item.get('shap_value', 0)):+.3f}",
            ]
        )
    story.append(_table(shap_rows, styles, widths=[7 * cm, 3 * cm, 3 * cm]))

    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            f"{labels['meta']}: {result.get('model_version', '—')} · {labels['request']}: {request_id}",
            styles["small"],
        )
    )
    story.append(Paragraph(labels["disclaimer"], styles["small"]))
    document.build(story)
    return buffer.getvalue()
