from __future__ import annotations

import html
import json
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ASSETS = ROOT / "submission_assets"


def font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wrap(draw: ImageDraw.ImageDraw, text: str, fnt, width: int):
    lines = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        line = ""
        for word in words:
            candidate = (line + " " + word).strip()
            if draw.textbbox((0, 0), candidate, font=fnt)[2] <= width:
                line = candidate
            else:
                if line:
                    lines.append(line)
                line = word
        if line:
            lines.append(line)
    return lines


def make_png(name: str, title: str, blocks: list[tuple[str, str]]) -> None:
    img = Image.new("RGB", (1400, 900), "#f8fafc")
    draw = ImageDraw.Draw(img)
    title_font = font(44, True)
    head_font = font(25, True)
    body_font = font(24)
    small_font = font(18)
    draw.rectangle((0, 0, 1400, 96), fill="#0f172a")
    draw.text((48, 28), title, fill="#ffffff", font=title_font)
    x, y = 48, 136
    palette = ["#0ea5a4", "#2563eb", "#be123c", "#7c3aed"]
    for i, (heading, body) in enumerate(blocks):
        bx = x + (i % 2) * 670
        by = y + (i // 2) * 330
        draw.rounded_rectangle((bx, by, bx + 620, by + 270), radius=8, fill="#ffffff", outline="#cbd5e1", width=2)
        draw.rectangle((bx, by, bx + 12, by + 270), fill=palette[i % len(palette)])
        draw.text((bx + 34, by + 26), heading, fill="#111827", font=head_font)
        ty = by + 72
        for line in wrap(draw, body, body_font, 530)[:7]:
            draw.text((bx + 34, ty), line, fill="#334155", font=body_font)
            ty += 34
    draw.text((48, 858), "Loan Performance Intelligence Engine | AI Track Prototype", fill="#64748b", font=small_font)
    img.save(ASSETS / name, optimize=True)


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def slide_xml(title: str, bullets: list[str]) -> str:
    bullet_xml = ""
    for bullet in bullets:
        bullet_xml += (
            "<a:p><a:pPr marL=\"342900\" indent=\"-171450\"><a:buChar char=\"-\"/>"
            "<a:defRPr sz=\"2500\"/></a:pPr><a:r><a:rPr lang=\"en-US\" sz=\"2500\"/>"
            f"<a:t>{esc(bullet)}</a:t></a:r></a:p>"
        )
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    <p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="685800" y="365760"/><a:ext cx="7772400" cy="731520"/></a:xfrm></p:spPr><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="3800" b="1"/><a:t>{esc(title)}</a:t></a:r></a:p></p:txBody></p:sp>
    <p:sp><p:nvSpPr><p:cNvPr id="3" name="Body"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="822960" y="1371600"/><a:ext cx="7772400" cy="4114800"/></a:xfrm></p:spPr><p:txBody><a:bodyPr/><a:lstStyle/>{bullet_xml}</p:txBody></p:sp>
  </p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""


def make_pptx(metrics: dict) -> None:
    slides = [
        ("Loan Performance Intelligence Engine", ["ML-first loan analytics prototype", "Profiles messy loan data, predicts performance, detects anomalies, simulates scenarios", "Copilot is grounded reviewer support, not a prediction engine"]),
        ("Data Intelligence", ["Column profiling, missingness, outliers, date checks, relationship breaks", "Record-level and batch-level data-quality scores", "Train/test drift report for numeric features"]),
        ("Modeling", ["Time-aware split by reporting month", "NumPy logistic models for delinquency, default, prepayment, exception", "Softmax next-state model and transition-matrix event curves"]),
        ("Validation Metrics", [f"Delinquency ROC-AUC: {metrics['next_3m_delinquency_flag']['roc_auc']:.3f}", f"Default ROC-AUC: {metrics['next_12m_default_flag']['roc_auc']:.3f}", f"Prepayment ROC-AUC: {metrics['next_12m_prepayment_flag']['roc_auc']:.3f}", f"Exception ROC-AUC: {metrics['exception_required']['roc_auc']:.3f}"]),
        ("Reviewer Workflow", ["submission.csv contains probabilities, next state, exception type, anomaly score, top drivers, action, confidence", "Top 20 reviewer-ready anomalies exported", "Prompt log includes accepted grounded summaries and a rejected overreach example"]),
    ]
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>""" + "".join(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' for i in range(1, len(slides) + 1)) + "</Types>"
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/></Relationships>"""
    slide_ids = "".join(f'<p:sldId id="{255+i}" r:id="rId{i}"/>' for i in range(1, len(slides) + 1))
    presentation = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:sldSz cx="9144000" cy="5143500" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/><p:sldIdLst>{slide_ids}</p:sldIdLst></p:presentation>"""
    pres_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">""" + "".join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>' for i in range(1, len(slides) + 1)) + "</Relationships>"
    with zipfile.ZipFile(ASSETS / "Loan_Performance_Intelligence_Engine_pitch_deck.pptx", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("ppt/presentation.xml", presentation)
        z.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        for i, (title, bullets) in enumerate(slides, 1):
            z.writestr(f"ppt/slides/slide{i}.xml", slide_xml(title, bullets))


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    make_png("snapshot_dashboard.png", "Loan Performance Intelligence Engine", [
        ("Prediction", "Time-aware non-LLM models score delinquency, default, prepayment, exception need, and next state."),
        ("Data Quality", "Profiling covers missingness, invalid relationships, drift, stale records, document gaps, and quality scores."),
        ("Anomaly Review", "Reviewer examples include anomaly score, exception type, model confidence, top drivers, and suggested action."),
        ("Scenario Stress", "Base, adverse-credit, and high-prepayment cases project portfolio rates by credit band."),
    ])
    make_png("snapshot_metrics.png", "Validation and Governance", [
        ("Delinquency ROC-AUC", f"{metrics['next_3m_delinquency_flag']['roc_auc']:.3f} with PR-AUC {metrics['next_3m_delinquency_flag']['pr_auc']:.3f}."),
        ("Default ROC-AUC", f"{metrics['next_12m_default_flag']['roc_auc']:.3f} with Brier {metrics['next_12m_default_flag']['brier']:.4f}."),
        ("Prepayment ROC-AUC", f"{metrics['next_12m_prepayment_flag']['roc_auc']:.3f} with F1 {metrics['next_12m_prepayment_flag']['f1_at_0_5']:.3f}."),
        ("Copilot Control", "Grounded reviewer notes are logged and labeled as recommendations, with rejected overreach examples."),
    ])
    make_pptx(metrics)
    form = """# Create Submission

## Title
Loan Performance Intelligence Engine: ML-First Loan Data Profiling, Risk Prediction, Anomaly Review, and Scenario Simulation

## Description
This prototype is an end-to-end Loan Performance Intelligence Engine for messy loan-level data. It profiles train/test data quality, engineers audit-friendly features, trains non-LLM models for delinquency, default, prepayment, exception review, and next-state prediction, builds a monthly transition model, detects reviewer-ready anomalies, simulates base/adverse/high-prepayment scenarios, and generates grounded reviewer notes.

The core predictive layer is implemented with reproducible NumPy/Pandas models rather than LLM classification. The LLM-style copilot layer is governed: it summarizes model evidence, validation rules, and data-dictionary context, logs prompts/outputs, labels all text as reviewer recommendation only, and includes a rejected overconfident-decision example.

Key artifacts include `submission.csv`, data intelligence report, model card, explainability report, scenario report, reviewer anomaly examples, prompt log, and AI Development Log.

## Theme
AI Track / FinTech / Loan Performance Intelligence

## Snapshots
Upload:
- `submission_assets/snapshot_dashboard.png`
- `submission_assets/snapshot_metrics.png`

## Video URL
Record a 5-minute walkthrough using the demo flow in `SUBMISSION_NOTES.md`, then paste the video link here.

## Presentation
Upload:
- `submission_assets/Loan_Performance_Intelligence_Engine_pitch_deck.pptx`

## Demo Link
Use your hosted repository or notebook/demo URL after uploading. Locally, the runnable prototype is this project folder.

## Repository URL
Paste your GitHub/Bitbucket repository URL after pushing this folder.

## Source Code
Upload:
- `Intain_AI_Assessment_source.zip`

## Instructions to Run
```bash
unzip Intain_AI_Assessment_source.zip
cd Intain_AI_Assessment
python3 -m pip install -r requirements.txt
python3 src/pipeline.py
```

Outputs are written to `outputs/`. If official organizer CSV files are available, place them in `data/` before running; otherwise the pipeline generates a schema-matched synthetic portfolio for reproducible review.

## Custom Attachment
Optional: upload `outputs/submission.csv` or the full `outputs/` folder as additional evidence.
"""
    (ROOT / "SUBMISSION_NOTES.md").write_text(form, encoding="utf-8")


if __name__ == "__main__":
    main()
