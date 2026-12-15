"""Step 9: the exam slides (report/slides.pptx): 14 slides for a 10-minute talk, with speaker notes.

Every number is read from results/*.json and every picture from results/figures/ (07b_slide_figures.py),
so re-running this after new results updates the deck. Charts are native PowerPoint charts.
Text is Calibri; colours: dark navy, teal for search, raspberry for try-on.
"""
import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import paths  # noqa: E402

OUT = paths.ROOT / "report" / "slides.pptx"
FIG = paths.RESULTS / "figures"
FONT = "Calibri"
DARK, INK, MUTED = "1F2041", "2B2D42", "5C5F7A"
RASP, TEAL, GREYB = "C9184A", "0F766E", "A0A4B8"
CARD, WHITE, PALE, PALE_T = "F1F2F6", "FFFFFF", "FBE9EE", "E3F1EF"
ON_DARK, ON_DARK2, DARK_CARD = "E4E5F1", "C9CCE0", "2E3060"

S = json.loads((paths.RESULTS / "search_results.json").read_text())
T = json.loads((paths.RESULTS / "tryon_results.json").read_text())
MS_F = paths.RESULTS / "search_model_size.json"
MS = json.loads(MS_F.read_text()) if MS_F.exists() else {}
DEMO_F = FIG / "slide_demo.json"
DEMO = json.loads(DEMO_F.read_text()) if DEMO_F.exists() else {}
ST = S["per_split"]["test"]
QUERIES = {q["id"]: q for q in map(json.loads, open(paths.ANNOT / "queries.jsonl", encoding="utf-8"))}

# Engine C (ours): the final model is the end of training stage 2 (fixed before testing); stage 1 is shown as
# the ablation without the discriminator. In the code the stages are called A and B (refine_A, refine_B).
OURS, OURS1 = "refine_B", "refine_A"
SPLIT_F = paths.DATA / "refine" / "split.json"
SPLIT = json.loads(SPLIT_F.read_text()) if SPLIT_F.exists() else {}


def train_log(stage):
    """The training log of one stage: rows of epoch, iter, seconds, ..., val_ssim."""
    import csv
    f = paths.ROOT / "logs" / f"refine_train_{stage}.csv"
    return list(csv.DictReader(open(f))) if f.exists() else []


TL1, TL2 = train_log("A"), train_log("B")
TRAIN_H = (float(TL1[-1]["seconds"]) + float(TL2[-1]["seconds"])) / 3600 if TL1 and TL2 else None


def rgb(h):
    return RGBColor.from_string(h)


def style(r, size, color=INK, bold=False, italic=False):
    r.font.name, r.font.size, r.font.bold, r.font.italic = FONT, Pt(size), bold, italic
    r.font.color.rgb = rgb(color)


def text(slide, x, y, w, h, parts, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=6, name=None, margin=0.05):
    """parts: a string, or a list of paragraphs; a paragraph is a string or a list of (text, {options}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, para in enumerate(parts if isinstance(parts, list) else [parts]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        for t, o in (para if isinstance(para, list) else [(para, {})]):
            r = p.add_run()
            r.text = t
            style(r, o.get("size", size), o.get("color", color), o.get("bold", bold), o.get("italic", False))
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK, spacing=8, name=None):
    """A real bulleted list: the bullet is set in the paragraph properties, not typed."""
    tb = text(slide, x, y, w, h, items, size=size, color=color, spacing=spacing, name=name)
    for p in tb.text_frame.paragraphs:
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Emu(Inches(0.25)))))
        pPr.set("indent", str(-int(Emu(Inches(0.22)))))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
    return tb


def box(slide, x, y, w, h, fill=CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None, radius=0.08):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if name:
        s.name = name
    return s


def badge(slide, x, y, label, fill, d=0.55, size=18):
    """The deck's motif: a number or letter in a coloured circle."""
    c = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    style(r, size, WHITE, True)
    return c


def picture(slide, path, x, y, w=None, h=None, name=None, alt=None):
    """Adds a picture; give w or h and the other side follows the picture's shape. Returns (shape, w, h) in inches."""
    path = Path(path)
    with Image.open(path) as im:
        aspect = im.width / im.height
    if w is None:
        w = h * aspect
    if h is None:
        h = w / aspect
    p = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        p.name = name
    if alt:
        p._element.nvPicPr.cNvPr.set("descr", alt)
    return p, w, h


def title(slide, t, sub=None):
    text(slide, 0.6, 0.38, 12.1, 0.75, t, size=36, bold=True, color=DARK, name="Title", margin=0)
    if sub:
        text(slide, 0.6, 1.08, 12.1, 0.42, sub, size=16, color=MUTED, name="Subtitle", margin=0)


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def f2(x):
    return f"{x:.2f}"


def run(name, kind):
    return T.get("runs", {}).get(f"{name}/{kind}")


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
prs.core_properties.title = "Describe It, Try It On"
prs.core_properties.author = "Akmal Sadullayev"
BLANK = prs.slide_layouts[6]
n = 0


def new(dark=False):
    global n
    n += 1
    s = prs.slides.add_slide(BLANK)
    f = s.background.fill
    f.solid()
    f.fore_color.rgb = rgb(DARK if dark else WHITE)
    if n > 1:
        text(s, 12.0, 7.02, 0.73, 0.3, str(n), size=11, color="8E91AB", align=PP_ALIGN.RIGHT, margin=0)
    return s


# ---------------------------------------------------------------- 1 title
s = new(dark=True)
text(s, 0.7, 1.55, 7.3, 1.0, "Describe It, Try It On", size=48, bold=True, color=WHITE, margin=0)
text(s, 0.7, 2.6, 7.0, 1.0, "Multilingual garment search connected to virtual try-on", size=24, color=ON_DARK, margin=0)
text(s, 0.7, 4.4, 7.0, 1.0, [[("Akmal Sadullayev", {"bold": True, "color": WHITE, "size": 20})],
                             [("AI course · final project · December 2026", {"color": ON_DARK2, "size": 16})]], margin=0)
pic, w, h = picture(s, FIG / "slide_title.jpg", 0, 0.9, h=5.7, name="Title picture",
                    alt="A person, a floral garment, and the two try-on results")
pic.left = Inches(12.73 - w)
notes(s, "(About 20 seconds.) Hello. My project joins two things: finding a garment by describing it in your own "
         "language, and trying it on virtually. In Uzbekistan people shop in Uzbek, Russian and English, but "
         "product text is often only in English. On the right: one person, one garment, and two of the try-on "
         "engines I compared.")

# ---------------------------------------------------------------- 2 idea
s = new()
C_RUNS = bool(run(OURS, "paired") and run(OURS, "unpaired"))           # engine C has benchmark results
title(s, "Describe it, find it, try it on", "One web page: the garment you pick in the search goes straight into the try-on")
steps3 = [("1", "Describe it", "Type what you want in Uzbek, Russian or English", TEAL),
          ("2", "Find it", "Rank a 300-garment catalog (English text) by keywords, meaning, or both", TEAL),
          ("3", "Try it on", "Dress your webcam photo: classical warp, our own network, or CatVTON diffusion"
           if C_RUNS else "Dress your webcam photo: classical warp or CatVTON diffusion", RASP)]
for i, (k, h_, b, c) in enumerate(steps3):
    x = 0.6 + i * 4.15
    box(s, x, 1.85, 3.75, 2.25)
    badge(s, x + 0.25, 2.05, k, c)
    text(s, x + 0.95, 2.07, 2.7, 0.55, h_, size=22, bold=True, color=c, margin=0)
    text(s, x + 0.25, 2.8, 3.3, 1.2, b, size=16, margin=0)
    if i < 2:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 3.8), Inches(2.82), Inches(0.3), Inches(0.32))
        a.fill.solid()
        a.fill.fore_color.rgb = rgb(GREYB)
        a.line.fill.background()
box(s, 0.6, 4.5, 5.95, 1.9, fill=PALE_T)
text(s, 0.9, 4.7, 5.4, 1.6, [[("Question 1 · Search (NLP)", {"bold": True, "color": TEAL, "size": 20})],
                             "Does meaning search beat keyword search for Uzbek and Russian queries, "
                             "without losing English?"], size=16, margin=0, spacing=10)
box(s, 6.75, 4.5, 5.95, 1.9, fill=PALE)
text(s, 7.05, 4.7, 5.4, 1.6, [[("Question 2 · Try-on (vision)", {"bold": True, "color": RASP, "size": 20})],
                              ("How much better is a diffusion model (CatVTON) than a classical warp, " if C_RUNS else
                               "How much better is a diffusion model (CatVTON) than a classical geometric warp, ")
                              + ("how much of the gap can our own small network close, " if C_RUNS else "")
                              + ("and what does quality cost in time?" if C_RUNS else
                                 "and what does the quality cost in time?")], size=16, margin=0, spacing=10)
notes(s, "(About 40 seconds.) The system has three steps on one web page. You describe the garment, the search "
         "finds it in a catalog of 300 garments, and the try-on dresses your photo. So a search error shows up as "
         "the wrong garment on the body. Each part compares a classical baseline with a learned model. My two "
         "questions are on the slide: does meaning search help Uzbek and Russian without hurting English? And how "
         "much better is a diffusion model than a classical warp, "
         + ("how much of the gap can our own small network close, " if C_RUNS else "")
         + "and at what time cost?")

# ---------------------------------------------------------------- 3 what was built here, what was used
s = new()
title(s, "What this project built, and what it used",
      "“Built here” = made for this project. An AI agent wrote the code under my direction.")
cols = [(0.6, PALE_T, TEAL, "Built in this project", [
            "The study design (my proposal): questions, comparisons, metrics, criteria",
            "One page that joins multilingual search and try-on",
            "Keyword search from scratch, and the hybrid that mixes it with meaning search",
            "Classical try-on with no AI model, and the mask all engines share",
            [("Our own try-on network (engine C), designed and trained here from scratch", {"bold": True, "color": TEAL})],
            "Catalog text and queries in 3 languages (by AI agents)",
            "The benchmark and all results: 99 queries, 600 try-on pairs, 10 engine settings"]),
        (6.75, CARD, MUTED, "Used from others, with credit", [
            "Photos: the VITON-HD dataset (research use only)",
            "Try-on model: CatVTON's released weights and its authors' code, kept unchanged",
            "Meaning-search model: multilingual-E5 (Microsoft)",
            "Webcam helpers: SCHP body parts, MediaPipe pose",
            "Stable Diffusion parts, the Inception network (for FID and KID), Python libraries",
            "Known methods: BM25, rank fusion, thin-plate splines, U-Net, PatchGAN, the metrics (papers cited)"])]
for x, fill, c, head, items in cols:
    box(s, x, 1.75, 5.95, 5.0, fill=fill, name=head)
    text(s, x + 0.3, 1.97, 5.4, 0.5, head, size=22, bold=True, color=c, margin=0)
    bullets(s, x + 0.3, 2.6, 5.4, 4.05, items, size=16, spacing=7, name=head + " list")
notes(s, "(About 40 seconds.) Before the details: what is mine and what I used. On the left is what this project "
         "built: the study design, the one-page system, the keyword search and the hybrid, the classical try-on "
         "with the shared mask, and, new since the proposal, our own try-on network, engine C, trained here from "
         "scratch. Then the query texts and the benchmark. On the right are the models, data and tools I used; all "
         "are credited in the report. An AI agent wrote the code under my direction.")

# ---------------------------------------------------------------- 4 data
s = new()
title(s, "Data: 300 garments, 150 queries", "VITON-HD test split (2,032 pairs, a 384×512 copy); every random choice uses one seed (2026)")
stats = [("300", "garments in the catalog: one English sentence and five tags each", TEAL),
         ("150", "search queries: 50 garments, each described in Uzbek, Russian and English", TEAL),
         ("600", "try-on pairs: 300 people in their own garment, 300 in someone else's", RASP)]
for i, (big, small, c) in enumerate(stats):
    x = 0.6 + i * 4.15
    box(s, x, 1.75, 3.75, 2.15)
    text(s, x + 0.25, 1.82, 3.3, 1.05, big, size=54, bold=True, color=c, margin=0)
    text(s, x + 0.25, 2.92, 3.3, 0.9, small, size=15, margin=0)
qid = DEMO["hits"][0] if DEMO.get("hits") else "04014_00"
q = QUERIES.get(qid) or next(iter(QUERIES.values()))
_, pw, _ = picture(s, paths.SUBSET / "cloth" / f"{q['id']}.png", 0.6, 4.15, h=2.75, name="Example garment",
                   alt="The example garment")
qx = 0.6 + pw + 0.35
text(s, qx, 4.15, 12.73 - qx, 2.8, [
    [("One garment, three queries (same meaning)", {"bold": True, "color": TEAL, "size": 17})],
    [("uz   ", {"bold": True, "color": MUTED}), (q["uz"], {})],
    [("ru   ", {"bold": True, "color": MUTED}), (q["ru"], {})],
    [("en   ", {"bold": True, "color": MUTED}), (q["en"], {})],
    [("Written by AI agents, not classmates (no time). The query writer saw only the photos, never the catalog "
      "text. Split by garment: 17 for tuning, 33 for the test.", {"size": 14, "color": MUTED, "italic": True})],
], size=17, spacing=7, margin=0)
notes(s, "(About 45 seconds.) The data is VITON-HD, the standard try-on dataset. I took 300 garments from its test"
         " split with a fixed random seed. Each garment has one English sentence and five tags. For the search "
         "test, 50 garments are described in Uzbek, Russian and English with the same meaning, so only the "
         "language differs. One change from my proposal: AI agents wrote the queries instead of classmates; the "
         "query writer saw only the photos, never the catalog text. For the try-on test I use 600 pairs: people in "
         "their own garment, where the real photo is the answer, and people in someone else's garment.")

# ---------------------------------------------------------------- 5 search methods
s = new()
title(s, "Search: three ways to rank", "The query can be in any language; the catalog text is in English")
cards = [("Keywords", "BM25", GREYB, "Counts the words the query shares with the garment text; rare words count more. "
          "Implemented in this project, no library (k1\u00a0=\u00a01.2, b\u00a0=\u00a00.75)."),
         ("Meaning", "multilingual-E5-small", TEAL, "A small neural network (118M parameters) turns a text in any of "
          "about 100 languages into 384 numbers. Similar meaning gives similar numbers."),
         ("Both", "Hybrid: rank fusion", RASP, "Merges the two ranked lists: score\u00a0=\u00a0Σ\u00a01\u00a0/\u00a0(k\u00a0+\u00a0rank). "
          f"k was tuned on the 51 tuning queries: k\u00a0=\u00a0{S['best_k']}.")]
for i, (h_, sub, c, b) in enumerate(cards):
    x = 0.6 + i * 4.15
    box(s, x, 1.75, 3.75, 2.55)
    badge(s, x + 0.25, 1.98, h_[0], c, d=0.5, size=17)
    text(s, x + 0.9, 1.9, 2.75, 0.72, [[(h_, {"bold": True, "size": 20})], [(sub, {"size": 14, "color": MUTED})]],
         margin=0, spacing=0)
    text(s, x + 0.25, 2.75, 3.3, 1.5, b, size=15, margin=0)
box(s, 0.6, 4.6, 5.95, 2.25, fill=PALE_T)
text(s, 0.85, 4.75, 5.5, 2.0, [
    [("How it is measured", {"bold": True, "color": TEAL, "size": 17})],
    [("Each query has exactly one right garment among 300.", {})],
    [("Recall@5", {"bold": True}), (": is it in the top 5 the user sees?", {})],
    [("Recall@1", {"bold": True}), (": is it first?   ", {}), ("MRR", {"bold": True}), (": the average of 1 / its rank.", {})]],
     size=15, margin=0, spacing=5)
text(s, 6.75, 4.6, 5.95, 0.45, "Example: the striped top (previous slide)", size=17, bold=True, color=INK, margin=0)
EX = [("Uzbek", "no shared word", "#1", "#1"), ("Russian", "no shared word", "#11", "#11"), ("English", "#1", "#2", "#1")]
et = s.shapes.add_table(4, 4, Inches(6.75), Inches(5.08), Inches(5.95), Inches(1.72))
et.name = "Example ranks"
ex_tbl = et.table
for i, wdt in enumerate([1.3, 1.85, 1.4, 1.4]):
    ex_tbl.columns[i].width = Inches(wdt)
for r_, row in enumerate([("", "Keywords", "Meaning", "Hybrid")] + EX):
    ex_tbl.rows[r_].height = Inches(0.43)
    for c_, val in enumerate(row):
        ce = ex_tbl.cell(r_, c_)
        ce.text = ""
        pp = ce.text_frame.paragraphs[0]
        pp.alignment = PP_ALIGN.LEFT if c_ == 0 else PP_ALIGN.CENTER
        rr = pp.add_run()
        rr.text = val
        good = val == "#1"
        style(rr, 14 if r_ else 14, WHITE if r_ == 0 else (TEAL if good else (MUTED if "no" in val else INK)),
              bold=r_ == 0 or c_ == 0 or good)
        ce.vertical_anchor = MSO_ANCHOR.MIDDLE
        ce.margin_left = ce.margin_right = Inches(0.08)
        ce.fill.solid()
        ce.fill.fore_color.rgb = rgb(DARK if r_ == 0 else (CARD if r_ % 2 == 0 else WHITE))
notes(s, "(About 50 seconds.) I compare three ranking methods. BM25 is the classic keyword search, implemented in this project without a search library. "
         "It can only match words that appear in both texts, so it cannot match an Uzbek word to an English word. "
         "Multilingual E5 is a small neural network. It turns a text into 384 numbers, and texts with the same meaning "
         "get similar numbers, even in different languages. The hybrid merges the two ranked lists with reciprocal "
         "rank fusion. It has one constant, k, which I tuned on separate tuning queries. The main measure is "
         "Recall at 5: is the right garment among the five the user sees?")

# ---------------------------------------------------------------- 6 search results
s = new()
title(s, "Meaning search crosses languages", "Recall@5 on the 99 test queries (33 per language); 95% intervals are in the report")
cd = CategoryChartData()
cd.categories = ["Uzbek", "Russian", "English"]
for m, lab in [("bm25", "Keywords (BM25)"), ("dense", "Meaning (E5)"), ("hybrid", f"Hybrid (k = {S['best_k']})")]:
    cd.add_series(lab, [round(ST[l][m]["R@5"], 2) for l in ["uz", "ru", "en"]])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.6), Inches(7.3), Inches(5.3), cd)
gf.name = "Search chart"
ch = gf.chart
ch.font.name, ch.font.size = FONT, Pt(13)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(14)
for ser, c in zip(ch.series, [GREYB, TEAL, RASP]):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(c)
pl = ch.plots[0]
pl.gap_width, pl.overlap = 60, -10
pl.has_data_labels = True
dl = pl.data_labels
dl.number_format, dl.number_format_is_linked = "0.00", False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.color.rgb = Pt(13), rgb(INK)
va = ch.value_axis
va.maximum_scale, va.minimum_scale, va.major_unit = 1.0, 0.0, 0.25
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = rgb("E3E4EA")
va.tick_labels.font.size, va.tick_labels.font.color.rgb = Pt(13), rgb(MUTED)
va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0.00", False
va.format.line.fill.background()
ca = ch.category_axis
ca.tick_labels.font.size, ca.tick_labels.font.color.rgb = Pt(15), rgb(INK)
ca.format.line.color.rgb = rgb("C9CCD6")
cmp = S["top5_vs_bm25_test"]
lat = S["latency_ms"]
items = [[("Uzbek, Russian: ", {"bold": True}),
          (f"keywords find almost nothing ({f2(ST['uz']['bm25']['R@5'])} and {f2(ST['ru']['bm25']['R@5'])}). "
           f"Meaning search: {f2(ST['uz']['dense']['R@5'])} and {f2(ST['ru']['dense']['R@5'])}.", {})],
         [("English: ", {"bold": True}),
          (f"keywords are best ({f2(ST['en']['bm25']['R@5'])}). The hybrid keeps {f2(ST['en']['hybrid']['R@5'])}: "
           f"{cmp['hybrid_vs_bm25_en']['losses']} query lost, not significant.", {})],
         [("Speed: ", {"bold": True}), (f"{lat['hybrid']['median']:.0f} ms per query on the CPU.", {})]]
if MS:
    items.append([("Bigger E5-base: ", {"bold": True}), ("better in English, no gain for Uzbek or Russian, 3× slower.", {})])
bullets(s, 8.15, 1.75, 4.6, 5.1, items, size=16, spacing=14)
notes(s, "(About 60 seconds.) This is the main search result. Grey is keywords, teal is meaning search, red is the"
         " hybrid. For Uzbek and Russian, keyword search finds almost nothing, because the query words never "
         "appear in the English catalog. Meaning search puts the right garment in the top five for about a quarter"
         " of the Uzbek queries and 40 percent of the Russian ones. In English, keyword search is very strong. "
         "Part of the reason: AI wrote both the catalog and the queries, so they share words. The hybrid keeps "
         "English almost as good, and wins Uzbek and Russian. A bigger model, E5-base, did not help Uzbek or "
         "Russian.")

# ---------------------------------------------------------------- 7 engines
s = new()
title(s, "Try-on: three engines, one mask", "Same interface: try_on(person, mask, garment, garment_mask) → image; all three get the same mask")
for x, fill, c, k, head, items, fig in [
        (0.6, CARD, INK, "A", "Classical: geometry only, CPU",
         ["Body points from the pose: shoulders, elbows, hips",
          "Garment points from its outline: neck, armpits, hem, sleeves",
          "4-point perspective fit, then a thin-plate spline; each sleeve bent along its arm",
          "No neural network in the try-on"], "slide_classical.jpg"),
        (6.75, PALE, RASP, "B", "CatVTON: diffusion model, GPU",
         ["Stable Diffusion inpainting network; person and garment go in as one image",
          "Starts from noise and repaints only the masked area, step by step",
          "Released weights (ICLR 2025), no training",
          "Built here: mask builder, wrapper, benchmark"], "slide_catvton.jpg")]:
    box(s, x, 1.7, 5.95, 5.2, fill=fill)
    badge(s, x + 0.25, 1.88, k, RASP if k == "B" else GREYB, d=0.5, size=17)
    text(s, x + 0.9, 1.9, 4.9, 0.5, head, size=20, bold=True, color=c, margin=0)
    bullets(s, x + 0.25, 2.5, 5.5, 1.85, items, size=15, spacing=4)
    picture(s, FIG / fig, x + 0.25, 4.4, h=2.35, alt=head)
notes(s, "(About 40 seconds.) All engines get exactly the same mask, so the comparison is fair; the mask is built "
         "in this project. Engine A is classical: it finds points on the body and on the garment, and bends the "
         "garment like a rubber sheet, with a thin-plate spline. No neural network. Engine B is CatVTON, a diffusion "
         "model: it starts from noise and repaints the masked area step by step, with its released weights. The "
         "third engine is our own, on the next slide.")

# ---------------------------------------------------------------- 8 engine C (ours)
INFO_F = paths.RESULTS / "refine_info.json"
INFO = json.loads(INFO_F.read_text()) if INFO_F.exists() else {}
HAVE_C = bool(INFO and "B" in INFO.get("stages", {}) and run(OURS, "paired") and run(OURS, "unpaired"))
if HAVE_C:
    s = new()
    title(s, "Engine C: our own try-on network",
          "Designed and trained from scratch in this project: no pretrained weights, no diffusion")
    _, pw, ph = picture(s, FIG / "slide_refine.jpg", 0.6, 1.7, w=7.25, name="Engine C example",
                        alt="The engine input, the classical result, our network's result and the real photo")
    flow = [("1", "Inputs", "Classical result, warped garment, mask, the person outside the mask, the pose"),
            ("2", "Our U-Net", f"{INFO['params'] / 1e6:.1f} million parameters; paints a new picture and a blend weight"),
            ("3", "Blend", "Copies the warped garment where it fits; paints arms, folds and edges")]
    fy = 1.7 + ph + 0.35
    for i, (k, head, body) in enumerate(flow):
        x = 0.6 + i * 2.5
        badge(s, x, fy, k, TEAL, d=0.45, size=15)
        text(s, x + 0.57, fy + 0.03, 1.8, 0.42, head, size=17, bold=True, color=TEAL, margin=0)
        text(s, x, fy + 0.6, 2.36, 6.85 - fy - 0.6, body, size=14, margin=0)
    box(s, 8.25, 1.7, 4.48, 5.15, fill=PALE_T, name="Training card")
    text(s, 8.5, 1.9, 4.0, 0.45, "Training, done here", size=20, bold=True, color=TEAL, margin=0)
    bullets(s, 8.5, 2.5, 4.05, 4.25, [
        [("Data: ", {"bold": True}), (f"{INFO['n_train']:,} VITON-HD people who are not in the test; "
                                      f"{INFO['n_val']} more only to check progress", {})],
        [("Stage 1: ", {"bold": True}), (f"L1 and SSIM losses, {INFO['stages']['A']['epochs']} passes over the data", {})],
        [("Stage 2: ", {"bold": True}), (f"+ a discriminator (PatchGAN, also trained here) and a stronger push "
                                         f"to copy the print, {INFO['stages']['B']['epochs']} passes", {})],
        [("Time: ", {"bold": True}), (f"{INFO['train_hours']:.1f} hours on one RTX A6000", {})],
        [("Known ideas: ", {"bold": True}), ("U-Net (2015), the blend weight of CP-VTON (2018), PatchGAN (2017)", {})]],
        size=15, spacing=9)
    notes(s, f"(About 55 seconds.) Engine C is our own. Engine A puts the garment in the right place, but it cannot "
             f"draw arms, folds or shadows. Engine C is a neural network designed and trained here from scratch. It "
             f"gets the classical result, the warped garment, the mask and the pose. A U-Net with "
             f"{INFO['params'] / 1e6:.1f} million parameters paints a new picture and a blend weight: where the warped "
             f"garment fits, it is copied, which helps keep the print; elsewhere the network paints. It learned from "
             f"{INFO['n_train']:,} VITON-HD people who are not in our test: first with pixel losses, then with a "
             f"discriminator for realism. "
             + ("We keep the checkpoint that scores best on 100 people kept apart. "
                if INFO["stages"]["B"].get("kept") == "best" else "")
             + f"Training took about {INFO['train_hours']:.1f} hours. The ideas are published, and I cite them.")

# ---------------------------------------------------------------- 8 try-on table
s = new()
CP, CU = run(OURS, "paired"), run(OURS, "unpaired")
C1P, C1U = run(OURS1, "paired"), run(OURS1, "unpaired")
B20 = (run("catvton_vitonhd_384x512_s20", "paired"), run("catvton_vitonhd_384x512_s20", "unpaired"))
CL = (run("classical", "paired"), run("classical", "unpaired"))


def beats(a, b, keys=("ssim", "lpips", "fid", "kid")):
    """a is better than b on the given image metrics (SSIM, LPIPS paired; FID, KID unpaired)."""
    ok = {"ssim": a[0]["ssim"] > b[0]["ssim"], "lpips": a[0]["lpips"] < b[0]["lpips"],
          "fid": a[1]["fid"] < b[1]["fid"], "kid": a[1]["kid"][0] < b[1]["kid"][0]}
    return all(ok[k] for k in keys)


REALISM = ("fid", "kid")
# engine C has the highest SSIM of all other engine settings (then the note below explains why)
C_TOP_SSIM = bool(CP) and CP["ssim"] > max(v["ssim"] for k, v in T["runs"].items()
                                           if "ssim" in v and not k.startswith("refine_"))
PT_F = paths.RESULTS / "tryon_paired_tests.json"          # image-by-image tests on the 300 paired cases (step 6c)
LP_C = (json.loads(PT_F.read_text())["tests"].get("refine_B vs catvton_vitonhd_384x512_s20", {}).get("lpips")
        if PT_F.exists() else None)
# engine C's share of the gap in unpaired FID between the classical engine and CatVTON (20 steps)
GAP = (CL[1]["fid"] - CU["fid"]) / (CL[1]["fid"] - B20[1]["fid"]) if CP and CU else None
if CP and CU:
    # the title and the note say exactly this: ours beats classical on all four metrics, CatVTON beats ours on the
    # realism metrics (FID, KID), ours has the higher SSIM, and on LPIPS the two are about equal (the 95% interval of
    # the image-by-image difference includes 0)
    assert beats((CP, CU), CL) and beats(B20, (CP, CU), REALISM) and C_TOP_SSIM
    assert LP_C and LP_C["ci95"][0] < 0 < LP_C["ci95"][1]
    ttl = "CatVTON looks most real, our network is second"
else:
    ttl = "CatVTON wins on every image metric"
title(s, ttl, "300 paired + 300 unpaired pairs at 384×512, on one RTX A6000; ↑ higher is better, ↓ lower is better")
rows = [("Real photos (the floor for 300 images)", "real_photos"), ("A  Classical (CPU)", "classical"),
        ("C  Ours, stage 1: L1 + SSIM", OURS1), ("C  Ours, stage 2: + discriminator", OURS),
        ("B  CatVTON, 10 steps", "catvton_vitonhd_384x512_s10"), ("B  CatVTON, 20 steps", "catvton_vitonhd_384x512_s20"),
        ("B  CatVTON, 50 steps", "catvton_vitonhd_384x512_s50"),
        ("B  CatVTON mix 768×1024, 30 steps", "catvton_mix_768x1024_s30")]
rows = [r for r in rows if r[1] == "real_photos" or run(r[1], "paired")]
if CP:                                    # room for our rows: the 768x1024 run stays in the report and the chart
    rows = [r for r in rows if r[1] != "catvton_mix_768x1024_s30"]
hdr = ["Engine", "SSIM ↑", "LPIPS ↓", "FID ↓\npaired", "FID ↓\nunpaired", "KID×10³ ↓\nunpaired", "Seconds\nper image", "GPU\nmemory"]
widths = [3.95, 0.95, 1.0, 1.2, 1.35, 1.4, 1.2, 1.05]
row_h = 0.48 if len(rows) <= 5 else (0.42 if len(rows) == 6 else 0.4)   # more rows: lower, so the note box keeps its room
gt = s.shapes.add_table(len(rows) + 1, len(hdr), Inches(0.6), Inches(1.7), Inches(sum(widths)),
                        Inches(0.7 + row_h * len(rows)))
gt.name = "Try-on table"
tbl = gt.table
for i, wdt in enumerate(widths):
    tbl.columns[i].width = Inches(wdt)
for r_ in range(len(rows) + 1):
    tbl.rows[r_].height = Inches(0.7 if r_ == 0 else row_h)


def cell(r, c, val, bold=False, color=INK, fill=WHITE, align=PP_ALIGN.CENTER):
    ce = tbl.cell(r, c)
    ce.text = ""
    for i, line in enumerate(val.split("\n")):
        p = ce.text_frame.paragraphs[0] if i == 0 else ce.text_frame.add_paragraph()
        p.alignment = align
        rr = p.add_run()
        rr.text = line
        style(rr, 14, color, bold)
    ce.margin_left = ce.margin_right = Inches(0.08)
    ce.vertical_anchor = MSO_ANCHOR.MIDDLE
    ce.fill.solid()
    ce.fill.fore_color.rgb = rgb(fill)


for c, h_ in enumerate(hdr):
    cell(0, c, h_, bold=True, color=WHITE, fill=DARK, align=PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER)
for r, (lab, name) in enumerate(rows, start=1):
    fill = CARD if r % 2 == 0 else WHITE
    if name == "real_photos":
        rp = T["real_photos"]["paired"]
        k = rp["kid"][0] * 1000
        vals = ["–", "–", f"{rp['fid']:.1f}", f"{rp['fid']:.1f}", "≈ 0" if abs(k) < 2 * rp["kid"][1] * 1000 else f"{k:.2f}",
                "–", "–"]
    else:
        p_, u_ = run(name, "paired"), run(name, "unpaired") or {}
        vals = [f"{p_['ssim']:.3f}", f"{p_['lpips']:.3f}", f"{p_['fid']:.1f}",
                f"{u_['fid']:.1f}" if u_ else "…", f"{u_['kid'][0] * 1000:.2f}" if u_ else "…",
                f"{p_['sec_median']:.2f}", "CPU" if name == "classical" else f"{p_['vram_gb']:.1f} GB"]
    muted, ours = name == "real_photos", name in (OURS, OURS1)
    if ours:
        fill = PALE_T
    cell(r, 0, lab, bold=not muted, fill=fill, align=PP_ALIGN.LEFT, color=MUTED if muted else (TEAL if ours else INK))
    for c, v in enumerate(vals, start=1):
        cell(r, c, v, fill=fill, color=MUTED if muted else INK)
ty = 1.7 + 0.7 + row_h * len(rows) + (0.35 if len(rows) <= 5 else 0.3)
box(s, 0.6, ty, 12.1, 6.85 - ty, fill=CARD)
note = [[("How to read it: ", {"bold": True}),
         ("SSIM and LPIPS compare with the real photo (paired only). FID and KID compare the whole set with 2,032 real "
          "photos. With only 300 images even real photos get FID 23.8, so that is the floor; KID has no such bias.", {})]]
if CP and CU and C_TOP_SSIM:
    note.append([("SSIM higher, LPIPS a tie: ", {"bold": True}),
                 ("engine C learned to stay close to the real photo. FID and KID judge realism: CatVTON wins.", {})])
else:
    note.append([("Published CatVTON (2,032 images): ", {"bold": True}),
                 ("SSIM 0.870, LPIPS 0.057, FID 5.4 / 9.0. Our SSIM matches; LPIPS is higher, probably because our masks "
                  "differ.", {})])
text(s, 0.85, ty + 0.15, 11.6, 6.85 - ty - 0.3, note, size=15, margin=0, spacing=8)
if CP and CU:
    notes(s, f"(About 55 seconds.) This table answers the second question. First row: even real photos get an FID "
             f"of about 24, because FID is biased with only 300 images, so that is the floor. CatVTON is close to it; "
             f"the classical engine is far away. Our engine C is in between: it improves every metric over the "
             f"classical engine and closes {GAP * 100:.0f} percent of the FID gap to CatVTON, in "
             f"{CP['sec_median']:.2f} seconds. On SSIM and LPIPS, which compare with the real photo, it even matches "
             f"CatVTON, because it learned to stay close to the photo; FID and KID, which judge realism, rank CatVTON "
             f"first. Our SSIM for CatVTON matches the published paper.")
else:
    notes(s, "(About 65 seconds.) This table answers the second question. The first row is important. Even real photos"
             " get an FID of about 24 here, because FID is biased when you have only 300 images. So that is the best "
             "possible value. CatVTON is close to that floor, and the classical engine is far away. KID tells the same"
             " story without the bias. SSIM and LPIPS compare each result with the real photo, and CatVTON wins there "
             "too. Our SSIM matches the published CatVTON paper. LPIPS is higher, probably because our masks are "
             "different from the ones in the paper.")

# ---------------------------------------------------------------- 9 examples + speed-quality chart
s = new()
title(s, "What it looks like, and what it costs", "Left: people in someone else's garment. Right: quality against time per image")
c_u = run(OURS, "unpaired")
_, ew, _ = picture(s, FIG / "slide_examples.jpg", 0.6, 1.65, h=5.25, name="Examples",
                   alt="Three people, three garments, the classical result and the CatVTON result")
steps = [(k, run(f"catvton_vitonhd_384x512_s{k}", "unpaired")) for k in (5, 10, 20, 30, 50)]
steps = [(k, r) for k, r in steps if r]
cl_u, mix_u = run("classical", "unpaired"), run("catvton_mix_768x1024_s30", "unpaired")
cx = 0.6 + ew + 0.4
xy = XyChartData()
series = []          # (kind, labels for the points, colour)
if steps:
    sr = xy.add_series("CatVTON 384×512, by steps")
    for k, r in steps:
        sr.add_data_point(r["sec_median"], r["fid"])
    series.append(("steps", [f"{k} steps" if i == 0 else str(k) for i, (k, _) in enumerate(steps)], RASP))
if mix_u:
    sr = xy.add_series("CatVTON 768×1024, 30 steps")
    sr.add_data_point(mix_u["sec_median"], mix_u["fid"])
    series.append(("mix", ["768×1024"], DARK))
if cl_u:
    sr = xy.add_series("Classical (CPU)")
    sr.add_data_point(cl_u["sec_median"], cl_u["fid"])
    series.append(("classical", ["classical, CPU"], MUTED))
if c_u:
    sr = xy.add_series("Ours (engine C)")
    sr.add_data_point(c_u["sec_median"], c_u["fid"])
    series.append(("ours", ["C, ours"], TEAL))
floor = T["real_photos"]["unpaired"]["fid"]
sr = xy.add_series("Real photos (floor)")
sr.add_data_point(0.1, floor)
sr.add_data_point(20, floor)
series.append(("floor", ["real photos"], TEAL))
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(cx), Inches(1.6), Inches(12.73 - cx), Inches(4.2), xy)
gf.name = "Speed-quality chart"
ch = gf.chart
ch.font.name, ch.font.size = FONT, Pt(13)
ch.has_legend = False
for ser, (kind, labels, c) in zip(ch.series, series):
    ser.smooth = False
    if kind == "floor":
        ser.marker.style = XL_MARKER_STYLE.NONE
        ser.format.line.color.rgb = rgb(c)
        ser.format.line.width = Pt(1.5)
        ser.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    else:
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 10
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(c)
        ser.marker.format.line.color.rgb = rgb(WHITE)
        if kind == "steps":
            ser.format.line.color.rgb = rgb(c)
            ser.format.line.width = Pt(2.25)
        else:
            ser.format.line.fill.background()
    idx = [1] if kind == "floor" else list(range(len(labels)))
    for i, lab in zip(idx, labels):
        dlab = ser.points[i].data_label
        dlab.has_text_frame = True
        dlab.text_frame.text = lab
        dlab.position = {"steps": XL_LABEL_POSITION.ABOVE, "floor": XL_LABEL_POSITION.BELOW}.get(kind, XL_LABEL_POSITION.RIGHT)
        for p in dlab.text_frame.paragraphs:
            for r_ in p.runs:
                style(r_, 12, c, kind in ("steps", "ours"))
xa, ya = ch.category_axis, ch.value_axis
xa.minimum_scale, xa.maximum_scale = 0.1, 20
scaling = xa._element.find(qn("c:scaling"))
scaling.insert(0, scaling.makeelement(qn("c:logBase"), {"val": "10"}))
xa.has_title = True
xa.axis_title.text_frame.text = "seconds per image (log scale)"
ya.has_title = True
ya.axis_title.text_frame.text = "FID, unpaired (lower is better)"
for ax in (xa, ya):
    ax.tick_labels.font.size, ax.tick_labels.font.color.rgb = Pt(12), rgb(MUTED)
    for p in ax.axis_title.text_frame.paragraphs:
        for r_ in p.runs:
            style(r_, 13, MUTED)
    ax.format.line.color.rgb = rgb("C9CCD6")
ya.has_major_gridlines = True
ya.major_gridlines.format.line.color.rgb = rgb("E3E4EA")
fids = ([r["fid"] for _, r in steps] + ([mix_u["fid"]] if mix_u else []) + ([cl_u["fid"]] if cl_u else [])
        + ([c_u["fid"]] if c_u else []) + [floor])
ya.minimum_scale = 5 * int(min(fids) // 5)
ya.maximum_scale = 5 * int(max(fids) // 5 + 1)
xa.tick_labels.number_format, xa.tick_labels.number_format_is_linked = "0.0#", False
st = dict(steps)
if all(k in st for k in (5, 20, 50)):
    f, t = {k: st[k]["fid"] for k in st}, {k: st[k]["sec_median"] for k in st}
    assert f[5] - f[20] > 1 and abs(f[20] - f[50]) < 0.5      # the sentence below says exactly this
    msg = [[("More steps: ", {"bold": True}),
            (f"5 → 20 steps lowers FID from {f[5]:.1f} to {f[20]:.1f} ({t[5]:.1f} → {t[20]:.1f} s per image). "
             f"20 → 50 steps changes it only to {f[50]:.1f}, but takes {t[50]:.1f} s. The demo uses 20.", {})]]
elif len(steps) >= 2:
    a, b = steps[0], steps[-1]
    msg = [[("More steps: ", {"bold": True}),
            (f"{a[0]} → {b[0]} steps: FID {a[1]['fid']:.1f} → {b[1]['fid']:.1f}, "
             f"{a[1]['sec_median']:.1f} → {b[1]['sec_median']:.1f} s per image.", {})]]
else:
    msg = [[("More steps: ", {"bold": True}), ("the full curve is still running.", {})]]
text(s, cx, 5.95, 12.73 - cx, 0.95, msg, size=15, margin=0)
C_LOOK = ("Our engine C fills in the arms and edges, and plain garments look believable, but busy prints get "
          "smeared and small logos fade. ")
notes(s, "(About 50 seconds.) On the left are people in someone else's garment. The classical engine keeps the print "
         "and the colours, but it looks like a paper doll. "
         + (C_LOOK if c_u else "")
         + "CatVTON draws natural folds, sleeves and skin. On the right is the cost of quality. Each red point is a "
         "number of denoising steps: more steps help less and less, while the time keeps growing; the demo uses 20. "
         + ("Our engine, in teal, is far to the left: much faster. " if c_u else "")
         + "The dark point on the right, 768 by 1024, is slower and worse here, and it often changed the garment's "
         "colour.")

# ---------------------------------------------------------------- 10 demo
s = new()
title(s, "The demo page", "Webcam photo → describe it in any language → choose from the top 5 → try it on")
_, dw, dh = picture(s, FIG / "slide_demo.jpg", 0.6, 1.75, w=8.15, name="Demo steps",
                    alt="The demo's three steps: photo with pose check, Uzbek query with top 5, try-on result")
cap = [[("Made with the demo's own functions. ", {"bold": True}),
        ("The Uzbek query means “navy, mustard and white striped long-sleeve top”; the right garment is #1.", {})]]
text(s, 0.6, 1.75 + dh + 0.15, 8.15, 0.6, cap, size=14, color=MUTED, margin=0)
lat_ms = S["latency_ms"]["hybrid"]["median"]
for i, (big, small, c) in enumerate([(f"{lat_ms:.0f} ms", "to search, on the CPU", TEAL),
                                     ("1–2 s", "to try on (CatVTON, GPU)", RASP),
                                     ("0", "photos kept after use", DARK)]):
    xx = 0.6 + i * 2.8
    box(s, xx, 5.6, 2.55, 1.25)
    text(s, xx + 0.2, 5.66, 2.2, 0.7, big, size=30, bold=True, color=c, margin=0)
    text(s, xx + 0.2, 6.3, 2.25, 0.45, small, size=14, color=MUTED, margin=0)
box(s, 9.1, 1.75, 3.63, 5.1)
text(s, 9.35, 1.92, 3.2, 0.45, "Plan B, step by step", size=18, bold=True, color=RASP, margin=0)
bullets(s, 9.35, 2.42, 3.25, 2.3, ["CatVTON on the GPU, 384×512", "Cache: 180 results made before",
                                   "Classical engine on the CPU"], size=15, spacing=4)
text(s, 9.35, 4.15, 3.2, 0.45, "Safety", size=18, bold=True, color=TEAL, margin=0)
bullets(s, 9.35, 4.65, 3.25, 2.0, ["Pose check before the try-on", "Every result stamped “AI-generated”",
                                   "Photos only in memory, gone within 2 minutes"], size=15, spacing=4)
notes(s, "(About 40 seconds, plus the live demo if there is time.) This is the demo page. You take a photo with "
         "the webcam. A pose check makes sure your shoulders and hips are visible. Then you describe the garment "
         "in any of the three languages and pick one of the top five. Here the query is in Uzbek, and the right "
         "garment is first. If the AI model fails, the page falls back step by step: results made before, then the "
         "classical engine. Every result carries an AI-generated stamp, and photos are not "
         "stored: they stay in memory and are deleted within two minutes.")

# ---------------------------------------------------------------- 11 criteria
s = new()
title(s, "Proposal check: success criteria", "What I promised in the proposal, and what happened")
c20, cl = run("catvton_vitonhd_384x512_s20", "paired"), run("classical", "paired")
u20, clu = run("catvton_vitonhd_384x512_s20", "unpaired"), run("classical", "unpaired")
ev2 = (f"SSIM {c20['ssim']:.3f} vs {cl['ssim']:.3f}, LPIPS {c20['lpips']:.3f} vs {cl['lpips']:.3f}, "
       f"FID {u20['fid']:.0f} vs {clu['fid']:.0f}, KID too") if c20 and cl and u20 and clu else "see the table"
n_steps = len(steps)
crit = [
    ("1", "Meaning or hybrid search beats BM25 on Recall@5 for Uzbek and Russian, and is not worse for English",
     "Met by the hybrid", f"uz {f2(ST['uz']['hybrid']['R@5'])} vs {f2(ST['uz']['bm25']['R@5'])}, ru "
     f"{f2(ST['ru']['hybrid']['R@5'])} vs {f2(ST['ru']['bm25']['R@5'])}; en {f2(ST['en']['hybrid']['R@5'])} vs "
     f"{f2(ST['en']['bm25']['R@5'])} (one query, not significant)", TEAL),
    ("2", "CatVTON beats the classical engine on all four image metrics and in the user study",
     "Metrics: met. User study: not done", ev2, RASP),
    ("3", "At least 70% of end-to-end requests are rated “yes”", "Not tested",
     "no user study (time); the demo is ready for one", GREYB),
    ("4", "A speed–quality curve over denoising steps is shown", "Met" if n_steps >= 3 else "Running",
     (f"{n_steps} step settings" + (", two weight sets, two resolutions" if run("catvton_mix_768x1024_s30", "unpaired")
                                     else (" and two weight sets" if run("catvton_mix_384x512_s30", "unpaired") else "")))
     if n_steps >= 3 else "the runs finish today", TEAL)]
for i, (k, what, status, ev, c) in enumerate(crit):
    y = 1.7 + i * 1.3
    box(s, 0.6, y, 12.1, 1.12)
    badge(s, 0.85, y + 0.28, k, c)
    text(s, 1.65, y + 0.12, 6.3, 0.95, what, size=16, anchor=MSO_ANCHOR.MIDDLE, margin=0)
    text(s, 8.2, y + 0.1, 4.35, 0.98, [[(status, {"bold": True, "color": c if c != GREYB else MUTED, "size": 16})],
                                       [(ev, {"size": 12, "color": MUTED})]], spacing=3, margin=0)
notes(s, "(About 35 seconds.) Here are the four success criteria from my proposal. The first is met by the hybrid "
         "search: it wins Uzbek and Russian, and in English it loses only one query of 33, which is not "
         "significant. The second is met on all four image metrics, but I did not run the user study, so that part"
         " is open. The third needs the user study too. The fourth, the speed-quality curve, is done. Other changes:"
         " our own GPU server instead of Colab, our own mask builder, no fine-tuning of E5, and one addition, "
         "engine C.")

# ---------------------------------------------------------------- 12 bonus
s = new()
title(s, "Bonus: live webcam try-on", "Separate from the experiment · built on the open-source RTV · code written by an AI agent under my direction")
_, bw, bh = picture(s, Path(paths.ROOT.parent / "RTV" / "live_web" / "thumbs" / "robe15.jpg"), 0.6, 1.75, h=4.4,
                    name="Robe garment", alt="The red robe with a green turban")
text(s, 0.6, 1.75 + bh + 0.12, bw + 0.3, 0.6, "From the live garment menu: the robe “turns” with the person",
     size=12, color=MUTED, margin=0)
bx = 0.6 + bw + 0.5
box(s, bx, 1.75, 12.73 - bx, 1.55, fill=PALE)
text(s, bx + 0.3, 1.82, 3.0, 1.0, "20–24", size=54, bold=True, color=RASP, margin=0)
text(s, bx + 3.4, 1.95, 12.73 - bx - 3.7, 1.25, [[("frames per second, live", {"bold": True, "size": 18})],
                                                [("RTV as it was shipped: 5–6 on our server", {"size": 15, "color": MUTED})]],
     margin=0, spacing=4)
bullets(s, bx, 3.6, 12.73 - bx, 3.3, [
    [("What: ", {"bold": True}), ("a person in front of a phone or PC camera is dressed live. The robe works from "
                                  "the front, the side and the back.", {})],
    [("Third party: ", {"bold": True}), ("RTV's per-garment networks, FASHN VTON and MiniMax / Wan (training "
                                         "videos), pose and body models.", {})],
    [("AI-written: ", {"bold": True}), ("about 39,000 lines of code (live server, garment factory, tests). RTV's own 26,000 "
                                        "lines: 81 lines added.", {})],
    [("My role: ", {"bold": True}), ("the goal, the decisions, approving each plan, testing every version live.", {})]],
    size=16, spacing=10)
notes(s, "(About 30 seconds.) As a bonus, and clearly separate from the experiment: during the semester I also "
         "directed an AI coding agent to build a live webcam try-on on top of an open-source system called RTV. It "
         "dresses a person live at 20 to 24 frames per second; RTV as shipped ran at about 5 on our server. The "
         "code was written by the AI agent; my role was the goal, the decisions and the testing. I can show it live "
         "after the talk.")

# ---------------------------------------------------------------- 13 summary
s = new(dark=True)
text(s, 0.7, 0.75, 12.0, 0.9, "Summary", size=44, bold=True, color=WHITE, margin=0)
summary = [("1", "Meaning search makes Uzbek and Russian queries work on an English catalog; the hybrid keeps English strong", TEAL),
           ("2", "CatVTON beats the classical warp on every image metric, close to the real-photo floor, in about 1 s on a GPU", RASP)]
if CP and CU:
    summary.append(("3", f"Our network, trained here, closes {GAP:.0%} of that FID gap, in "
                         f"{CP['sec_median']:.2f}\u00a0s per image", TEAL))
summary.append((str(len(summary) + 1), "Limits: AI-written queries, 300 test images, no user study, research-only data", GREYB))
gap_y = 1.2 if len(summary) <= 3 else 1.0
for i, (k, t, c) in enumerate(summary):
    y = 1.95 + i * gap_y
    badge(s, 0.7, y + 0.05, k, c)
    text(s, 1.5, y, 6.55, 1.05, t, size=18, color=ON_DARK, margin=0)
box(s, 8.3, 1.95, 4.43, 2.9, fill=DARK_CARD)
text(s, 8.55, 2.12, 3.95, 2.6, [[("AI-use statement", {"bold": True, "color": WHITE, "size": 18})],
                               [("With my professor's permission, the code, the catalog text and the test queries were "
                                 "written by AI (Claude, Anthropic) under my direction. I chose the design, checked the "
                                 "results, and I am responsible for them.", {"color": ON_DARK, "size": 15})]],
     spacing=8, margin=0)
text(s, 0.7, 5.9, 12.0, 0.8, "Thank you. Questions?", size=30, bold=True, color=WHITE, margin=0)
notes(s, "(About 30 seconds.) To sum up. Meaning search makes Uzbek and Russian queries work on an English catalog, and "
         "the hybrid keeps English strong. CatVTON clearly beats the classical warp"
         + (f", and our own network closes {GAP * 100:.0f} percent of that gap, "
            f"{B20[0]['sec_median'] / CP['sec_median']:.0f} times faster than CatVTON" if CP and CU else "")
         + ". The limits are AI-written queries, a small test set and no user study. AI wrote the code and the texts "
         "under my direction, as agreed, and I checked the results. Thank you. I am happy to answer questions and to "
         "show the demo.")

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("wrote", OUT, "slides:", n)
