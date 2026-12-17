"""Build a polished 15-slide widescreen PowerPoint deck using genuine charts & screenshots."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "presentation" / "AI_Powered_Medical_Image_Analysis_Mohammad_Tashfeen.pptx"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Theme palette (matches website clinical teal / sky / dark PACS slate)
NAVY = RGBColor(0x0B, 0x12, 0x20)
NAVY_2 = RGBColor(0x13, 0x20, 0x36)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
TEAL_BRIGHT = RGBColor(0x14, 0xB8, 0xA6)
SKY = RGBColor(0x02, 0x84, 0xC7)
SKY_LIGHT = RGBColor(0xE0, 0xF2, 0xFE)
TEAL_LIGHT = RGBColor(0xCC, 0xFB, 0xF1)
BG = RGBColor(0xF4, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x0F, 0x17, 0x2A)
INK_2 = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
RED = RGBColor(0xB9, 0x1C, 0x1C)

FONT = "Calibri"


def set_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_color=WHITE, line_color=None, line_pt=1.0, radius=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        try:
            sh.adjustments[0] = 0.04
        except Exception:
            pass
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if line_color is not None:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    return sh


def add_text(slide, x, y, w, h, text, size=14, bold=False, color=INK, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items, size=13, color=INK_2, space_after=7):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if isinstance(item, tuple):
            lead, rest = item
            r1 = p.add_run()
            r1.text = f"▸ {lead}: "
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = TEAL
            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT
            r2.font.size = Pt(size)
            r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = f"▸ {item}"
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def add_picture_fit(slide, path: Path, x, y, max_w, max_h, border=True):
    if not path.exists():
        add_rect(slide, x, y, max_w, max_h, fill_color=SKY_LIGHT, line_color=BORDER)
        add_text(slide, x, y, max_w, max_h, f"[Missing image: {path.name}]", align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, color=MUTED)
        return
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    fw, fh = iw * ratio, ih * ratio
    px = x + (max_w - fw) / 2
    py = y + (max_h - fh) / 2
    if border:
        add_rect(slide, px - 0.04, py - 0.04, fw + 0.08, fh + 0.08, fill_color=WHITE, line_color=BORDER, line_pt=0.75)
    slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(fw), height=Inches(fh))


def add_chrome(slide, kicker, title, slide_num, total_slides=15):
    set_bg(slide, BG)
    # Top accent bar
    add_rect(slide, 0, 0, 13.333, 0.09, fill_color=TEAL)
    add_text(slide, 0.65, 0.28, 8.0, 0.3, kicker.upper(), size=10, bold=True, color=TEAL)
    add_text(slide, 0.65, 0.54, 11.5, 0.52, title, size=24, bold=True, color=INK)
    add_rect(slide, 0.65, 1.09, 12.03, 0.02, fill_color=BORDER)
    # Footer
    add_rect(slide, 0, 7.04, 13.333, 0.46, fill_color=WHITE, line_color=BORDER, line_pt=0.5)
    add_text(slide, 0.65, 7.12, 6.5, 0.28, "Developed by Mohammad Tashfeen  ·  AI-Powered Medical Image Analysis", size=9.5, bold=True, color=INK_2)
    add_text(slide, 7.2, 7.12, 5.0, 0.28, "Educational demonstration only — not a medical diagnosis", size=8.5, color=MUTED, align=PP_ALIGN.RIGHT)
    add_text(slide, 12.25, 7.12, 0.6, 0.28, f"{slide_num}/{total_slides}", size=9, bold=True, color=TEAL, align=PP_ALIGN.RIGHT)


def add_table(slide, x, y, w, h, headers, rows, font_size=10.5):
    t_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = t_shape.table
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.font.name = FONT
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
    for r_idx, row in enumerate(rows):
        bg_c = WHITE if r_idx % 2 == 0 else RGBColor(0xF8, 0xFA, 0xFC)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = FONT
            p.font.size = Pt(font_size - 0.5)
            p.font.bold = (c_idx == 0)
            p.font.color.rgb = INK if c_idx == 0 else INK_2


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------- SLIDE 1: Title Slide ----------
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    add_rect(s1, 0, 0, 0.18, 7.5, fill_color=TEAL_BRIGHT)
    add_rect(s1, 0.85, 1.35, 3.35, 0.42, fill_color=NAVY_2, line_color=TEAL_BRIGHT, line_pt=1.2, radius=True)
    add_text(s1, 0.95, 1.40, 3.15, 0.34, "Developed by Mohammad Tashfeen", size=12, bold=True, color=TEAL_BRIGHT, align=PP_ALIGN.CENTER)

    add_text(s1, 0.85, 2.05, 7.2, 1.85, "AI-Powered Medical\nImage Analysis", size=42, bold=True, color=WHITE, line_spacing=1.08)
    add_text(
        s1, 0.85, 3.92, 6.7, 1.05,
        "Chest X-Ray Classification (Normal vs Pneumonia) using TensorFlow/Keras,\n"
        "OpenCV, MobileNetV2 Transfer Learning, Custom CNN, Grad-CAM,\n"
        "Flask REST API, and an Interactive Virtual Simulation Website",
        size=15, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.35,
    )
    # Real KPI pills
    pills = [("5,856", "Audited X-Rays"), ("0.9599", "Test ROC-AUC"), ("99.7%", "Sensitivity"), ("18/18", "Tests Passing")]
    for i, (num, lbl) in enumerate(pills):
        px = 0.85 + i * 1.65
        add_rect(s1, px, 5.3, 1.5, 0.88, fill_color=NAVY_2, line_color=RGBColor(0x1E, 0x29, 0x3B), radius=True)
        add_text(s1, px, 5.4, 1.5, 0.4, num, size=19, bold=True, color=TEAL_BRIGHT, align=PP_ALIGN.CENTER)
        add_text(s1, px, 5.82, 1.5, 0.28, lbl, size=9.5, color=RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER)

    add_picture_fit(s1, PROJECT_ROOT / "outputs/gradcam/sample_gradcam_pneumonia.png", 7.85, 1.95, 4.95, 3.3, border=False)
    add_text(s1, 7.85, 5.35, 4.95, 0.5, "Live MobileNetV2 Grad-CAM output on a public CC BY 4.0 test radiograph.\nEducational demonstration only — not a medical diagnostic tool.", size=9.5, color=RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER)
    add_text(s1, 0.85, 6.72, 11.6, 0.35, "Dataset: Kermany et al. (2018) · Mendeley Data V2 (doi:10.17632/rscbjbr9sj.2) · CC BY 4.0 · December 2026", size=9.5, color=RGBColor(0x64, 0x74, 0x8B))

    # ---------- SLIDE 2: Project Overview ----------
    s2 = prs.slides.add_slide(blank)
    add_chrome(s2, "01 · Overview", "Project Overview & Clearly Defined Scope", 2)
    add_rect(s2, 0.65, 1.38, 6.0, 4.95, fill_color=WHITE, line_color=BORDER, radius=True)
    add_text(s2, 0.92, 1.58, 5.4, 0.35, "What This System Demonstrates", size=16, bold=True, color=TEAL)
    add_bullets(s2, 0.92, 2.02, 5.4, 4.1, [
        ("Primary Task", "Binary chest X-ray classification — NORMAL (0) vs PNEUMONIA (1)."),
        ("Virtual Simulation", "Safe educational workflow using public CC BY 4.0 radiographs — zero hospital access or patient PHI required."),
        ("End-to-End Engineering", "Dataset audit → OpenCV preprocessing → CNN & MobileNetV2 training → Evaluation → Grad-CAM → Flask API → Web UI."),
        ("Dual-Model Benchmark", "Genuine comparison on identical held-out official test images (n = 624)."),
        ("Honest Transparency", "Reports both false positives and false negatives, train-to-test shift, and medical safety disclaimers."),
    ], size=13, space_after=10)

    add_picture_fit(s2, PROJECT_ROOT / "screenshots/01_Homepage.png", 6.95, 1.45, 5.7, 3.8)
    add_rect(s2, 6.95, 5.42, 5.7, 0.9, fill_color=AMBER_BG, line_color=RGBColor(0xFD, 0xE6, 0x8A), radius=True)
    add_text(s2, 7.12, 5.52, 5.36, 0.72, "Scope Note: While broader healthcare AI covers X-rays, MRIs, and CT scans, this implementation focuses strictly on pediatric AP chest radiographs rather than pretending to detect every disease.", size=10.5, color=AMBER)

    # ---------- SLIDE 3: Problem Statement ----------
    s3 = prs.slides.add_slide(blank)
    add_chrome(s3, "02 · Problem Statement", "Why Medical Imaging Needs Careful AI Research", 3)
    cards = [
        ("High Review Volume", "Hospitals and diagnostic centers generate thousands of radiographs daily that require careful expert interpretation.", SKY),
        ("Visual Complexity", "Subtle opacity patterns in pneumonia and overlapping thoracic structures make consistent manual review challenging.", TEAL),
        ("Leakage & Shift Risks", "Careless AI demos hide data leakage, duplicate images, or train-to-test contrast shift — leading to inflated claims.", RED),
    ]
    for i, (ct, cd, col) in enumerate(cards):
        cx = 0.65 + i * 4.1
        add_rect(s3, cx, 1.55, 3.85, 2.35, fill_color=WHITE, line_color=BORDER, radius=True)
        add_rect(s3, cx, 1.55, 3.85, 0.1, fill_color=col)
        add_text(s3, cx + 0.22, 1.85, 3.4, 0.4, ct, size=16, bold=True, color=col)
        add_text(s3, cx + 0.22, 2.35, 3.4, 1.35, cd, size=12.5, color=INK_2, line_spacing=1.35)

    add_rect(s3, 0.65, 4.28, 12.03, 2.2, fill_color=WHITE, line_color=BORDER, radius=True)
    add_text(s3, 0.95, 4.5, 11.4, 0.35, "Our Engineering Approach to the Problem", size=15, bold=True, color=TEAL)
    add_bullets(s3, 0.95, 4.92, 11.4, 1.4, [
        "Build a reproducible computer vision pipeline with strict patient-level grouping and SHA-256 / pHash leakage auditing.",
        "Evaluate sensitivity AND specificity — never rely solely on overall accuracy when false negatives and false positives carry distinct risks.",
        "Wrap genuine model inference in a validated API with clear educational disclaimers and zero fabricated clinical claims.",
    ], size=12.5, space_after=8)

    # ---------- SLIDE 4: Objectives ----------
    s4 = prs.slides.add_slide(blank)
    add_chrome(s4, "03 · Objectives", "Core Project Objectives & Engineering Deliverables", 4)
    objs = [
        ("01", "Dataset Audit", "Validate 5,856 public radiographs for corruption, duplicates & patient-ID overlap."),
        ("02", "Preprocessing", "Implement shared OpenCV grayscale, 256×256 resizing & architecture-specific normalization."),
        ("03", "Baseline CNN", "Design & train a regularized Custom Grayscale CNN (256×256×1) from scratch."),
        ("04", "Transfer Learning", "Evaluate MobileNetV2 (ImageNet) & assess ResNet50 CPU/RAM feasibility."),
        ("05", "Rigorous Metrics", "Measure Accuracy, Precision, Sensitivity, Specificity, F1, ROC-AUC, PR-AUC & CM."),
        ("06", "Explainability", "Generate real Grad-CAM heatmaps with honest attention-map limitations."),
        ("07", "Flask API", "Deploy /health, /model-info, /metrics & magic-byte-validated /predict endpoints."),
        ("08", "Web Portfolio", "Deliver responsive UI, Guest Access, live Playwright screenshots, tests & docs."),
    ]
    for i, (num, ot, od) in enumerate(objs):
        col = i % 4
        row = i // 4
        ox = 0.65 + col * 3.06
        oy = 1.55 + row * 2.55
        add_rect(s4, ox, oy, 2.86, 2.2, fill_color=WHITE, line_color=BORDER, radius=True)
        add_text(s4, ox + 0.2, oy + 0.2, 0.8, 0.35, num, size=18, bold=True, color=SKY)
        add_text(s4, ox + 0.2, oy + 0.62, 2.46, 0.38, ot, size=14.5, bold=True, color=INK)
        add_text(s4, ox + 0.2, oy + 1.08, 2.46, 0.95, od, size=11.5, color=INK_2, line_spacing=1.28)

    # ---------- SLIDE 5: Industry Applications ----------
    s5 = prs.slides.add_slide(blank)
    add_chrome(s5, "04 · Industry Context", "Healthcare AI Applications & Educational Boundaries", 5)
    apps = [
        ("Hospitals & Emergency", "Research prototypes explore triage prioritization workflows for reviewing large queues of urgent chest radiographs."),
        ("Radiology Research", "Computer vision supports pattern-discovery studies across X-ray, brain MRI, and CT benchmarks using labeled public corpora."),
        ("Diagnostic Labs", "Standardized preprocessing and automated QA checks help flag unreadable, blank, or low-contrast image captures."),
        ("Health-Tech Engineering", "Containerized inference APIs, model metadata registries, and explainability overlays form the backbone of medical MLOps."),
    ]
    for i, (at, ad) in enumerate(apps):
        ax = 0.65 + (i % 2) * 6.15
        ay = 1.55 + (i // 2) * 2.0
        add_rect(s5, ax, ay, 5.88, 1.72, fill_color=WHITE, line_color=BORDER, radius=True)
        add_rect(s5, ax, ay, 0.1, 1.72, fill_color=TEAL if i % 2 == 0 else SKY)
        add_text(s5, ax + 0.28, ay + 0.22, 5.35, 0.35, at, size=15, bold=True, color=INK)
        add_text(s5, ax + 0.28, ay + 0.64, 5.35, 0.9, ad, size=12, color=INK_2, line_spacing=1.3)

    add_rect(s5, 0.65, 5.75, 12.03, 0.92, fill_color=AMBER_BG, line_color=RGBColor(0xFD, 0xE6, 0x8A), radius=True)
    add_text(s5, 0.9, 5.9, 11.5, 0.62, "Important Safety Boundary:  This project is an educational software-engineering demonstration. It does NOT replace radiologists, is NOT clinically validated or regulator-approved, and must NOT be used for real patient diagnosis or treatment decisions.", size=11.5, bold=False, color=AMBER)

    # ---------- SLIDE 6: Dataset & Leakage Audit ----------
    s6 = prs.slides.add_slide(blank)
    add_chrome(s6, "05 · Dataset & Integrity", "Kermany et al. (2018) Chest X-Ray Dataset & Leakage Audit", 6)
    add_table(s6, 0.65, 1.4, 5.95, 2.3,
              ["Split", "NORMAL", "PNEUMONIA", "Total"],
              [
                  ["Train Sub (patient-grouped)", "1,139", "2,885", "4,024"],
                  ["Val Sub (patient-grouped)", "201", "512", "713"],
                  ["Official Val (source)", "8", "8", "16"],
                  ["Held-Out Test (untouched)", "234", "390", "624"],
                  ["Total Official Audited", "1,583", "4,273", "5,856"],
              ], font_size=10.5)
    add_bullets(s6, 0.65, 3.92, 5.95, 2.65, [
        ("Source & License", "Mendeley Data V2 (doi:10.17632/rscbjbr9sj.2), CC BY 4.0."),
        ("Integrity Checks", "0 missing, 0 corrupted, 0 label/filename mismatches."),
        ("Duplicate Removal", "26 intra-train exact SHA-256 duplicates removed; 0 train↔test SHA-256 or pHash overlap."),
        ("Patient-ID Audit", "170 scoped patient-ID overlap tokens conservatively removed from training (457 imgs). Verified 0 train_sub ↔ val_sub overlap."),
        ("Limitation", "Single-center pediatric AP cohort (ages 1–5) with class imbalance (~72% Pneumonia)."),
    ], size=11.2, space_after=6)
    add_picture_fit(s6, PROJECT_ROOT / "outputs/visualizations/class_distribution.png", 6.85, 1.4, 5.85, 3.05)
    add_picture_fit(s6, PROJECT_ROOT / "outputs/visualizations/sample_dataset_grid.png", 6.85, 4.58, 5.85, 2.25)

    # ---------- SLIDE 7: Tech Stack ----------
    s7 = prs.slides.add_slide(blank)
    add_chrome(s7, "06 · Technology Stack", "Selected Technologies & Technical Justification", 7)
    stack_rows = [
        ["Deep Learning", "TensorFlow 2.22.0 (CPU), Keras 3.16.0", "Matches PDF specification; compact .keras artifacts"],
        ["Architectures", "Custom Grayscale CNN & MobileNetV2", "Baseline vs lightweight ImageNet transfer learning"],
        ["Image Processing", "OpenCV 4.11, NumPy 2.3, Pillow 13, imagehash", "Content validation, grayscale, resize, pHash dedup"],
        ["Evaluation & Viz", "scikit-learn 1.6, Matplotlib 3.11, GradientTape", "Clinically relevant metrics, curves & Grad-CAM"],
        ["Backend & API", "Flask 3.1.3, Flask-CORS, SQLite, Werkzeug", "Lightweight REST deployment with hashed auth"],
        ["Frontend UI", "Modular ES6 SPA, CSS3, Canvas Charts", "Zero CDN failure; fast local Windows startup"],
        ["QA & Delivery", "pytest 9.0, Playwright/Chromium, python-pptx", "18 automated tests & genuine live screenshots"],
    ]
    add_table(s7, 0.65, 1.55, 12.03, 3.7, ["Layer", "Tools & Versions", "Engineering Rationale"], stack_rows, font_size=11.5)
    add_rect(s7, 0.65, 5.55, 12.03, 1.0, fill_color=TEAL_LIGHT, line_color=TEAL_BRIGHT, radius=True)
    add_text(s7, 0.9, 5.72, 11.5, 0.68, "Environment Optimization:  Benchmarked on 2-vCPU / 1.9 GiB RAM CPU-only hardware. Setting TF_ENABLE_ONEDNN_OPTS=0 eliminated a TensorFlow 2.22 oneDNN eager deadlock and stabilized RAM around ~650 MB.", size=12, color=INK)

    # ---------- SLIDE 8: System Architecture ----------
    s8 = prs.slides.add_slide(blank)
    add_chrome(s8, "07 · System Architecture", "Modular End-to-End Pipeline & Data Flow", 8)
    stages = [
        ("1. Data & Audit", "Public CC BY 4.0\nSHA-256 / pHash\nPatient Grouping", NAVY),
        ("2. Validation", "Magic Bytes\nPillow/OpenCV\nBlank & Size Guard", TEAL),
        ("3. Preprocessing", "256×256 Gray\n224×224 RGB\nTrain-Only Aug", SKY),
        ("4. Deep Learning", "Custom CNN\nMobileNetV2\nSaved .keras", TEAL),
        ("5. Inference & XAI", "Thread-Safe Engine\nProb + Threshold\nGrad-CAM", SKY),
        ("6. Flask API & UI", "REST + SQLite\nGuest Mode\nHTML/JSON Reports", NAVY),
    ]
    for i, (st, sd, col) in enumerate(stages):
        sx = 0.65 + i * 2.02
        add_rect(s8, sx, 1.75, 1.85, 2.0, fill_color=col, radius=True)
        add_text(s8, sx + 0.1, 1.98, 1.65, 0.4, st, size=12.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text(s8, sx + 0.1, 2.48, 1.65, 1.05, sd, size=10.5, color=RGBColor(0xE2, 0xE8, 0xF0), align=PP_ALIGN.CENTER, line_spacing=1.35)
        if i < 5:
            add_text(s8, sx + 1.83, 2.52, 0.22, 0.4, "→", size=16, bold=True, color=TEAL, align=PP_ALIGN.CENTER)

    add_table(s8, 0.65, 4.18, 12.03, 2.38,
              ["API Endpoint", "Method", "Function"],
              [
                  ["/health  &  /api/health", "GET", "Service & active model file availability check (200 OK / 503 Degraded)"],
                  ["/model-info  &  /metrics", "GET", "Architecture metadata, preprocessing spec, class mapping & evaluation JSON"],
                  ["/predict  &  /api/predict", "POST", "Multipart image upload or sample_id JSON → validated inference + Grad-CAM"],
                  ["/api/auth/*  &  /api/reports/*", "GET/POST", "Local auth, Continue as Guest (Mohammad Tashfeen), HTML/JSON report export"],
              ], font_size=11)

    # ---------- SLIDE 9: Preprocessing & Augmentation ----------
    s9 = prs.slides.add_slide(blank)
    add_chrome(s9, "08 · Image Preprocessing", "Preprocessing Pipeline & Anatomically Safe Augmentation", 9)
    add_picture_fit(s9, PROJECT_ROOT / "outputs/visualizations/preprocessing_pipeline.png", 0.65, 1.4, 12.03, 2.75)
    add_picture_fit(s9, PROJECT_ROOT / "outputs/visualizations/augmentation_examples.png", 0.65, 4.3, 12.03, 2.05)
    add_text(s9, 0.65, 6.45, 12.03, 0.45, "Training-only augmentation: rotation ±8°, shift ±6%, zoom ±8%, brightness ±8%.  Horizontal flip is intentionally disabled to preserve AP thoracic laterality (heart on left, liver dome on right).  Validation & test sets are never augmented.", size=11, bold=True, color=TEAL, align=PP_ALIGN.CENTER)

    # ---------- SLIDE 10: Custom CNN Architecture ----------
    s10 = prs.slides.add_slide(blank)
    add_chrome(s10, "09 · Option A — Baseline", "Custom Grayscale CNN Architecture (256×256×1)", 10)
    add_bullets(s10, 0.65, 1.45, 5.7, 3.6, [
        ("Input Tensor", "Exact 256×256×1 grayscale normalized to [0.0, 1.0]."),
        ("Feature Extractor", "4× [Conv2D (16→32→64→128) + BatchNorm + MaxPooling2D] with stride-2 stem for CPU efficiency."),
        ("Classification Head", "GlobalAveragePooling2D (avoids huge Flatten overfitting) + Dense(64, ReLU) + Dropout(0.4) + Sigmoid."),
        ("Compact Size", "106,433 parameters · 1.29 MB .keras · ~53.8 ms CPU forward pass."),
        ("Training Setup", "Class weights (0: 1.7665, 1: 0.6974), Adam, EarlyStopping (stopped epoch 9), ReduceLROnPlateau."),
    ], size=12, space_after=8)
    add_rect(s10, 0.65, 5.15, 5.7, 1.35, fill_color=SKY_LIGHT, line_color=SKY, radius=True)
    add_text(s10, 0.85, 5.28, 5.3, 1.1, "Key Engineering Finding:\nValidation ROC-AUC reached 0.9941, and test ROC-AUC reached 0.9458. However, its val-tuned threshold (0.260) over-predicted Pneumonia under test shift (36.8% specificity vs 53.4% at default 0.50 cutoff).", size=10.8, color=INK)
    add_picture_fit(s10, PROJECT_ROOT / "outputs/charts/custom_cnn_accuracy.png", 6.6, 1.45, 6.08, 3.0)
    add_picture_fit(s10, PROJECT_ROOT / "outputs/charts/custom_cnn_confusion_matrix.png", 7.3, 4.55, 4.7, 2.32)

    # ---------- SLIDE 11: Transfer Learning ----------
    s11 = prs.slides.add_slide(blank)
    add_chrome(s11, "10 · Option B/C — Transfer Learning", "MobileNetV2 Transfer Learning & ResNet50 Assessment", 11)
    add_picture_fit(s11, PROJECT_ROOT / "outputs/charts/mobilenetv2_accuracy.png", 0.65, 1.4, 5.85, 3.05)
    add_picture_fit(s11, PROJECT_ROOT / "outputs/charts/mobilenetv2_loss.png", 6.83, 1.4, 5.85, 3.05)
    add_table(s11, 0.65, 4.65, 12.03, 1.95,
              ["Architecture", "Option", "Status", "Params / Size", "Decision Rationale"],
              [
                  ["MobileNetV2 (224×224×3)", "B/C", "Trained & Selected", "2.42M / 9.81 MB", "Best val/test AUC (0.9599), F1 (0.8811), Sensitivity (99.7%), ~90 ms CPU"],
                  ["Custom CNN (256×256×1)", "A", "Trained & Evaluated", "106K / 1.29 MB", "Solid lightweight baseline (0.9458 AUC), more false positives than MobileNetV2"],
                  ["ResNet50 (224×224×3)", "B", "Assessed Only", "~23.6M / ~98 MB", "Deferred honestly: heavy footprint for 2-vCPU / 1.9 GiB RAM CPU host"],
              ], font_size=10.5)

    # ---------- SLIDE 12: Model Evaluation & Comparison ----------
    s12 = prs.slides.add_slide(blank)
    add_chrome(s12, "11 · Model Evaluation", "Side-by-Side Held-Out Test Comparison (n = 624)", 12)
    add_picture_fit(s12, PROJECT_ROOT / "outputs/charts/model_comparison_bars.png", 0.65, 1.38, 12.03, 3.25)
    add_table(s12, 0.65, 4.78, 12.03, 1.85,
              ["Model (Threshold)", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC", "PR-AUC"],
              [
                  ["MobileNetV2 (val thr=0.555) ★", "83.17%", "78.90%", "99.74%", "55.56%", "0.8811", "0.9599", "0.9728"],
                  ["MobileNetV2 (default 0.500)", "82.05%", "77.80%", "99.74%", "52.56%", "0.8742", "0.9599", "0.9728"],
                  ["Custom CNN (val thr=0.260)", "75.96%", "72.39%", "99.49%", "36.75%", "0.8380", "0.9458", "0.9506"],
                  ["Custom CNN (default 0.500)", "81.89%", "77.98%", "98.97%", "53.42%", "0.8723", "0.9458", "0.9506"],
              ], font_size=10.5)

    # ---------- SLIDE 13: Confusion Matrix & ROC ----------
    s13 = prs.slides.add_slide(blank)
    add_chrome(s13, "12 · Error Analysis", "Confusion Matrix, ROC Curve & False-Positive / False-Negative Trade-off", 13)
    add_picture_fit(s13, PROJECT_ROOT / "outputs/charts/mobilenetv2_confusion_matrix.png", 0.65, 1.4, 5.45, 3.85)
    add_picture_fit(s13, PROJECT_ROOT / "outputs/charts/roc_curve_comparison.png", 6.35, 1.4, 6.33, 3.85)
    add_rect(s13, 0.65, 5.45, 5.85, 1.25, fill_color=AMBER_BG, line_color=RGBColor(0xFD, 0xE6, 0x8A), radius=True)
    add_text(s13, 0.85, 5.56, 5.45, 1.0, "False Positives (FP = 104 / 234 NORMAL): Elevated under known Kermany train-to-test shift (val specificity was 97.5%). Could prompt unnecessary follow-up if misused without physician review.", size=10.5, color=AMBER)
    add_rect(s13, 6.83, 5.45, 5.85, 1.25, fill_color=RGBColor(0xFE, 0xF2, 0xF2), line_color=RGBColor(0xFE, 0xCA, 0xCA), radius=True)
    add_text(s13, 7.03, 5.56, 5.45, 1.0, "False Negatives (FN = 1 / 390 PNEUMONIA): High sensitivity (99.74%) minimizes missed positive cases, which is critical in screening research because delayed review carries higher clinical risk.", size=10.5, color=RED)

    # ---------- SLIDE 14: Live App Screenshots & Grad-CAM ----------
    s14 = prs.slides.add_slide(blank)
    add_chrome(s14, "13 · Live Application", "Genuine Running Application Screenshots & Grad-CAM", 14)
    add_picture_fit(s14, PROJECT_ROOT / "screenshots/05b_Dashboard_With_Activity.png", 0.65, 1.38, 5.9, 3.55)
    add_picture_fit(s14, PROJECT_ROOT / "screenshots/15_Prediction_Result.png", 6.78, 1.38, 5.9, 3.55)
    add_picture_fit(s14, PROJECT_ROOT / "screenshots/07_Image_Upload.png", 0.65, 5.08, 3.85, 1.78)
    add_picture_fit(s14, PROJECT_ROOT / "screenshots/09_Preprocessing.png", 4.73, 5.08, 3.85, 1.78)
    add_picture_fit(s14, PROJECT_ROOT / "screenshots/23_Mobile_Homepage.png", 8.81, 5.08, 3.85, 1.78)

    # ---------- SLIDE 15: Testing, Safety, Future & Developer Credit ----------
    s15 = prs.slides.add_slide(blank)
    set_bg(s15, NAVY)
    add_rect(s15, 0, 0, 13.333, 0.1, fill_color=TEAL_BRIGHT)
    add_text(s15, 0.65, 0.35, 8.0, 0.3, "14 · TESTING, SAFETY & NEXT STEPS", size=10, bold=True, color=TEAL_BRIGHT)
    add_text(s15, 0.65, 0.62, 11.5, 0.55, "Verification Summary, Limitations & Future Roadmap", size=25, bold=True, color=WHITE)

    cols = [
        ("Automated Testing", [
            "18 / 18 pytest unit, ML, API & auth tests PASSED.",
            "24 genuine Playwright screenshots captured (0 console errors, 0 failed requests).",
            "Caught & fixed: missing-model KeyError, SPA 404 route, mobile header wrap & TF oneDNN deadlock.",
            "Honest auth status: Google OAuth & SMTP require .env keys; local demo fallback active.",
        ]),
        ("Safety & Limitations", [
            "Educational demonstration only — NOT a medical diagnostic tool.",
            "Grad-CAM visualizes relative model sensitivity (even highlighting radiographic markers), NOT proof of disease.",
            "Single-center pediatric AP cohort; lacks multi-hospital external validation.",
            "Privacy-first: uploaded images decoded in memory & discarded immediately.",
        ]),
        ("Future Improvements", [
            "External multi-center validation (NIH ChestX-ray14 / CheXpert).",
            "Probability calibration (temperature / Platt scaling) for shifted distributions.",
            "Lung-field segmentation to suppress marker & border shortcuts.",
            "Bacterial vs Viral 3-class classification & HTTPS cloud deployment.",
        ]),
    ]
    for i, (ht, blts) in enumerate(cols):
        cx = 0.65 + i * 4.1
        add_rect(s15, cx, 1.5, 3.85, 3.8, fill_color=NAVY_2, line_color=RGBColor(0x1E, 0x29, 0x3B), radius=True)
        add_rect(s15, cx, 1.5, 3.85, 0.08, fill_color=TEAL_BRIGHT if i != 1 else RGBColor(0xF5, 0x9E, 0x0B))
        add_text(s15, cx + 0.22, 1.75, 3.4, 0.35, ht, size=15, bold=True, color=TEAL_BRIGHT if i != 1 else RGBColor(0xFC, 0xD3, 0x4D))
        add_bullets(s15, cx + 0.2, 2.22, 3.45, 2.9, blts, size=11, color=RGBColor(0xE2, 0xE8, 0xF0), space_after=9)

    add_rect(s15, 0.65, 5.68, 12.03, 1.25, fill_color=NAVY_2, line_color=TEAL_BRIGHT, line_pt=1.2, radius=True)
    add_text(s15, 0.95, 5.88, 7.6, 0.48, "Developed by Mohammad Tashfeen", size=22, bold=True, color=WHITE)
    add_text(s15, 0.95, 6.38, 8.2, 0.35, "AI-Powered Medical Image Analysis  ·  Full-Stack Computer Vision Portfolio Project  ·  START_APPLICATION.bat", size=11, color=RGBColor(0x94, 0xA3, 0xB8))
    add_text(s15, 9.0, 6.08, 3.4, 0.5, "Deliverable ZIP Ready\nCC BY 4.0 · Educational Only", size=11, bold=True, color=TEAL_BRIGHT, align=PP_ALIGN.RIGHT)

    prs.save(str(OUT_PATH))
    print(f"Saved presentation: {OUT_PATH} ({OUT_PATH.stat().st_size / 1024**2:.2f} MB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
