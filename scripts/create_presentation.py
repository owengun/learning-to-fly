#!/usr/bin/env python3
"""
Generate a minimalist, uncluttered, executive-level 8-slide PowerPoint deck for CS572.
- Generous white space, zero visual clutter (removed nested cards and heavy borders)
- Uncompressed, 100% native aspect-ratio plots
- Clean typography, high-impact numbers, punchy single-line takeaways
"""
import os
import re
from PIL import Image
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml import parse_xml

PPTX_PATH = '/Users/sehwanhong/Documents/Education/KAIST-PhD/2026-Fall/CS572/progress-report/progress_presentation_slides.pptx'
FIG_DIR = '/Users/sehwanhong/Documents/Education/KAIST-PhD/2026-Fall/CS572/progress-report/figures'

prs = pptx.Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

# Elegant Minimalist Palette
C_NAVY = RGBColor(12, 24, 48)
C_BLUE = RGBColor(24, 90, 168)
C_ACCENT = RGBColor(225, 95, 20)
C_DARK = RGBColor(35, 40, 50)
C_WHITE = RGBColor(255, 255, 255)
C_LIGHT_BG = C_WHITE  # Unified Pure White Background across all slides
C_PANEL_BG = RGBColor(255, 255, 255)
C_BORDER = RGBColor(220, 226, 236)
C_MUTED = RGBColor(115, 125, 140)
C_GRAY = C_MUTED
C_GREEN = RGBColor(34, 145, 65)
C_RED = RGBColor(210, 45, 45)

def set_slide_background(slide, color=C_WHITE):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color
    return bg

def disable_shadow(shape):
    """Completely remove any drop shadow or 3D effect from a DrawingML shape."""
    if not hasattr(shape, '_element'):
        return
    # 1. Clear effectRef in style (set idx to 0 = no effect in theme)
    style = shape._element.find('{http://schemas.openxmlformats.org/presentationml/2006/main}style')
    if style is not None:
        effectRef = style.find('{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef')
        if effectRef is not None:
            effectRef.set('idx', '0')
    
    # 2. Add explicit empty <a:effectLst/> in spPr to override any style inheritance
    spPr = getattr(shape._element, 'spPr', None)
    if spPr is not None:
        effectLst = spPr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}effectLst')
        if effectLst is None:
            spPr.append(parse_xml('<a:effectLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'))
        else:
            for child in list(effectLst):
                effectLst.remove(child)

def add_header(slide, title_text, subtitle_text=None, slide_num=None):
    header_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.48), Inches(11.733), Inches(1.0))
    tf = header_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    
    # Main Slide Title
    p1 = tf.paragraphs[0]
    p1.text = title_text
    p1.font.size = Pt(29)
    p1.font.bold = True
    p1.font.color.rgb = C_NAVY
    
    # Subtitle / Takeaway line
    if subtitle_text:
        p2 = tf.add_paragraph()
        p2.text = subtitle_text
        p2.font.size = Pt(15)
        p2.font.color.rgb = C_MUTED
        p2.space_before = Pt(4)
        
    # Discreet bottom-right slide number
    if slide_num:
        fn_box = slide.shapes.add_textbox(Inches(11.5), Inches(7.05), Inches(1.0), Inches(0.35))
        tf_fn = fn_box.text_frame
        tf_fn.margin_left = tf_fn.margin_top = tf_fn.margin_right = tf_fn.margin_bottom = 0
        p_fn = tf_fn.paragraphs[0]
        p_fn.text = f"{slide_num} / 8"
        p_fn.font.size = Pt(11)
        p_fn.font.color.rgb = RGBColor(160, 170, 185)
        p_fn.alignment = PP_ALIGN.RIGHT

# Unified Physical Corner Radius across all slides (R = 0.14 inches ≈ 10 pt / 3.5 mm)
# In DrawingML: Radius = min(w, h) * adj  ==>  adj = Radius / min(w, h)
CARD_CORNER_RADIUS = 0.14

def add_card(slide, left, top, width, height, bg_color=C_PANEL_BG, border_color=C_BORDER, corner_r=CARD_CORNER_RADIUS):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    if border_color:
        card.line.color.rgb = border_color
        card.line.width = Pt(1)
    else:
        card.line.fill.background()
    
    # Strictly unify the physical corner radius across all cards regardless of aspect ratio
    min_dim = min(width, height)
    if min_dim > 0 and corner_r is not None:
        adj = min(0.5, max(0.0, corner_r / min_dim))
        card.adjustments[0] = adj
    
    # Completely remove shadow on card borders
    disable_shadow(card)
    return card

def add_picture_fit(slide, img_path, box_left, box_top, max_w, max_h):
    if not os.path.exists(img_path):
        print(f"Warning: Image not found: {img_path}")
        return None
    with Image.open(img_path) as im:
        orig_w, orig_h = im.size
    aspect = orig_w / orig_h
    box_aspect = max_w / max_h
    if box_aspect > aspect:
        final_h = max_h
        final_w = final_h * aspect
    else:
        final_w = max_w
        final_h = final_w / aspect
    final_left = box_left + (max_w - final_w) / 2.0
    final_top = box_top + (max_h - final_h) / 2.0
    return slide.shapes.add_picture(img_path, Inches(final_left), Inches(final_top), Inches(final_w), Inches(final_h))

def render_math_paragraph(p, text, color, size=15):
    p.alignment = PP_ALIGN.CENTER
    symbols = {
        r'\Delta t': 'Δt',
        r'\Delta': 'Δ',
        r'\alpha': 'α',
        r'\nabla': '∇',
        r'\cdot': '·',
        r'\approx': '≈',
        r'\in': '∈',
        r'\|': '‖',
        r'\tau': 'τ',
        r'\times': '×',
        r'\dots': '...',
        r'\exp': 'exp',
        r'\text{ms}': 'ms',
        r'\{': '{',
        r'\}': '}'
    }
    for k, v in symbols.items():
        text = text.replace(k, v)
        
    pattern = re.compile(r'(_\{[^}]+\}|\^\{[^}]+\}|_[a-zA-Z0-9αΔ]|\^[a-zA-Z0-9αΔ]|[^_^\n]+)')
    tokens = pattern.findall(text)
    for tok in tokens:
        if tok.startswith('_{') and tok.endswith('}'):
            r = p.add_run()
            r.text = tok[2:-1]
            r.font.size = Pt(size * 0.72)
            r.font.bold = True
            r.font.color.rgb = color
            r._r.get_or_add_rPr().set('baseline', '-25000')
        elif tok.startswith('^{') and tok.endswith('}'):
            r = p.add_run()
            r.text = tok[2:-1]
            r.font.size = Pt(size * 0.72)
            r.font.bold = True
            r.font.color.rgb = color
            r._r.get_or_add_rPr().set('baseline', '30000')
        elif tok.startswith('_'):
            r = p.add_run()
            r.text = tok[1:]
            r.font.size = Pt(size * 0.72)
            r.font.bold = True
            r.font.color.rgb = color
            r._r.get_or_add_rPr().set('baseline', '-25000')
        elif tok.startswith('^'):
            r = p.add_run()
            r.text = tok[1:]
            r.font.size = Pt(size * 0.72)
            r.font.bold = True
            r.font.color.rgb = color
            r._r.get_or_add_rPr().set('baseline', '30000')
        else:
            r = p.add_run()
            r.text = tok
            r.font.size = Pt(size)
            r.font.bold = True
            r.font.color.rgb = color

# ==============================================================================
# SLIDE 1: Title Slide (Section Divider)
# ==============================================================================
s1 = prs.slides.add_slide(blank_layout)
set_slide_background(s1, C_WHITE)

# Left Accent Bar (Vertically centered)
acc = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.5), Inches(2.25), Inches(0.14), Inches(2.4))
acc.fill.solid()
acc.fill.fore_color.rgb = C_ACCENT
acc.line.fill.background()
disable_shadow(acc)

t_box = s1.shapes.add_textbox(Inches(1.85), Inches(2.20), Inches(10.2), Inches(2.6))
tf1 = t_box.text_frame
tf1.word_wrap = True

p_main = tf1.paragraphs[0]
p_main.text = "Part 3: Future-Reference Preview"
p_main.font.size = Pt(50)
p_main.font.bold = True
p_main.font.color.rgb = C_NAVY

p_main2 = tf1.add_paragraph()
p_main2.text = "Anticipatory Trajectory Tracking for Agile Quadrotor Flight"
p_main2.font.size = Pt(32)
p_main2.font.bold = True
p_main2.font.color.rgb = C_BLUE
p_main2.space_before = Pt(12)

# ==============================================================================
# SLIDE 2: Motivation: Point-to-Point Bias & Curvature Blindness
# ==============================================================================
s2 = prs.slides.add_slide(blank_layout)
set_slide_background(s2, C_WHITE)
add_header(s2, "Motivation: Point-to-Point Bias & Curvature Blindness",
           "Why reactive single-setpoint tracking fails on agile, high-speed flight paths", slide_num=2)

col_w = 3.65
col_h = 5.45
problems = [
    ("01", "Point-to-Point Bias", "Single Instantaneous Setpoint",
     "The baseline agent only observes current target r_t.\n\nActs merely as an isolated position regulator with zero perception of upcoming path geometry.", C_RED),
    ("02", "Curvature Blindness", "No Trajectory Lookahead",
     "Cannot foresee upcoming curvature changes before entering turns.\n\nInevitably leads to delayed attitude tilt, corner clipping, and severe overshoot.", C_ACCENT),
    ("03", "Physical Actuator Delay", "50~150ms Rotational Latency",
     "Quadrotors have rotational inertia and a 20ms motor time constant.\n\nTilting the thrust vector takes 100ms; proactive banking before turns is mandatory.", C_BLUE)
]
for i, (num, title, sub, desc, col) in enumerate(problems):
    left = 0.8 + i * 4.05
    add_card(s2, left, 1.55, col_w, col_h)
    tb = s2.shapes.add_textbox(Inches(left + 0.28), Inches(1.75), Inches(col_w - 0.56), Inches(5.0))
    tf = tb.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = num
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = col
    
    p1 = tf.add_paragraph()
    p1.text = title
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = C_NAVY
    p1.space_before = Pt(6)
    
    p_sub = tf.add_paragraph()
    p_sub.text = sub.upper()
    p_sub.font.size = Pt(13.5)
    p_sub.font.bold = True
    p_sub.font.color.rgb = C_MUTED
    p_sub.space_before = Pt(2)
    
    p2 = tf.add_paragraph()
    p2.text = desc
    p2.font.size = Pt(16)
    p2.font.color.rgb = C_DARK
    p2.space_before = Pt(14)

# ==============================================================================
# SLIDE 3: Technical Modifications: What We Changed
# ==============================================================================
s3 = prs.slides.add_slide(blank_layout)
set_slide_background(s3, C_WHITE)
add_header(s3, "Technical Modifications: What We Changed",
           "Three core mathematical formulations for anticipatory feedforward flight", slide_num=3)

mods = [
    ("MODIFICATION 01", "Future Preview State",
     [(r"e_{t+k\Delta t} = r_{t+k\Delta t} - p_t", 18.5),
      (r"o_t^{new} = [ o_t^{base}, e_t, \dots, e_{t+N\Delta t} ]", 17.5)],
     ["Translates waypoints into drone-centric relative frame.",
      "Supplies upcoming path geometry for proactive feedforward banking."], C_BLUE),
    ("MODIFICATION 02", "Gaussian Attractor Reward",
     [(r"r(e_t) = \exp( -\alpha \|e_t\|^2 ),   \alpha = 50.0", 18.0),
      (r"\nabla_e r = -2\alpha e_t \exp( -\alpha \|e_t\|^2 )", 18.0)],
     ["Replaces standard L1 and L2 penalty formulations.",
      "Creates a steep 1.0cm attractor funnel driving sub-2cm precision."], C_ACCENT),
    ("MODIFICATION 03", "Latency-Matched Horizon",
     [(r"T_{lookahead} = N \cdot \Delta t \approx 150\text{ms}", 18.5),
      (r"N \in \{1, 2, 3\},   \Delta t \in [50, 500]\text{ms}", 18.0)],
     ["Matches rotational inertia (50ms) + thrust tilt latency (100ms).",
      "Replaces reactive delay with anticipatory attitude tilt before turns."], C_GREEN)
]

for i, (tag, title, eq_list, bullets, col) in enumerate(mods):
    left = 0.8 + i * 4.05
    # Outer Card (bottom = 7.00")
    add_card(s3, left, 1.55, col_w, col_h, bg_color=C_PANEL_BG, border_color=C_BORDER)
    
    # Header text box (Tag + Title)
    tb_h = s3.shapes.add_textbox(Inches(left + 0.25), Inches(1.75), Inches(col_w - 0.50), Inches(0.95))
    tf_h = tb_h.text_frame
    tf_h.word_wrap = True
    p0 = tf_h.paragraphs[0]
    p0.text = tag
    p0.font.size = Pt(13.5)
    p0.font.bold = True
    p0.font.color.rgb = col
    
    p1 = tf_h.add_paragraph()
    p1.text = title
    p1.font.size = Pt(21)
    p1.font.bold = True
    p1.font.color.rgb = C_NAVY
    p1.space_before = Pt(3)
    
    # Formula Box: snug fit to formula, positioned slightly down, horizontally & vertically centered
    box_w = 3.25
    box_h = 1.25
    box_left = left + (col_w - box_w) / 2.0
    box_top = 3.00
    
    f_bg = RGBColor(245, 248, 252) if col == C_BLUE else (RGBColor(254, 247, 243) if col == C_ACCENT else RGBColor(245, 252, 246))
    f_border = RGBColor(210, 225, 245) if col == C_BLUE else (RGBColor(250, 220, 200) if col == C_ACCENT else RGBColor(210, 240, 215))
    add_card(s3, box_left, box_top, box_w, box_h, bg_color=f_bg, border_color=f_border, corner_r=0.10)
    
    tb_eq = s3.shapes.add_textbox(Inches(box_left), Inches(box_top), Inches(box_w), Inches(box_h))
    tf_eq = tb_eq.text_frame
    tf_eq.word_wrap = True
    tf_eq.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_eq.margin_left = tf_eq.margin_right = tf_eq.margin_top = tf_eq.margin_bottom = 0
    for idx, (eq, eq_sz) in enumerate(eq_list):
        p_eq = tf_eq.paragraphs[0] if idx == 0 else tf_eq.add_paragraph()
        if idx > 0:
            p_eq.space_before = Pt(6)
        render_math_paragraph(p_eq, eq, col, size=eq_sz)
        
    # Bottom Bullet points (anchored to bottom boundary at 6.25" for generous 0.75" bottom margin)
    tb_b = s3.shapes.add_textbox(Inches(left + 0.25), Inches(4.45), Inches(col_w - 0.50), Inches(1.80))
    tf_b = tb_b.text_frame
    tf_b.word_wrap = True
    tf_b.vertical_anchor = MSO_ANCHOR.BOTTOM
    tf_b.margin_left = tf_b.margin_right = tf_b.margin_top = tf_b.margin_bottom = 0
    for b_idx, bullet in enumerate(bullets):
        p_b = tf_b.paragraphs[0] if b_idx == 0 else tf_b.add_paragraph()
        p_b.text = "• " + bullet
        p_b.font.size = Pt(14)
        p_b.font.color.rgb = C_DARK
        if b_idx > 0:
            p_b.space_before = Pt(11)

# ==============================================================================
# SLIDE 4: Methodology: Full-Factorial Ablation (117 Models) - UNCOMPRESSED HEATMAP
# ==============================================================================
s4 = prs.slides.add_slide(blank_layout)
set_slide_background(s4, C_WHITE)
add_header(s4, "Methodology: Full-Factorial Matrix Ablation (117 Models)",
           "Systematic evaluation of 3 modifications: 39 configs × 3 seeds (175.5M total steps)", slide_num=4)

# Top 3 Experimental Design Cards (Extending Slide 3's 3 Modifications)
exp_dimensions = [
    ("EXPERIMENT 01 · REWARD TOPOLOGY", "3 Formulations",
     "Gaussian Exp vs Quadratic (L2) vs Absolute (L1)", C_BLUE),
    ("EXPERIMENT 02 · PREVIEW HORIZON", "4 Lookahead Steps",
     "N ∈ {0, 1, 2, 3} (N=0 is Reactive Baseline)", C_ACCENT),
    ("EXPERIMENT 03 · TIME INTERVAL", "4 Sampling Intervals",
     "Δt ∈ {50, 100, 200, 500} ms (T = N · Δt)", C_GREEN)
]
for i, (tag, val, desc, col) in enumerate(exp_dimensions):
    left = 0.8 + i * 4.05
    add_card(s4, left, 1.55, 3.65, 1.20)
    tb = s4.shapes.add_textbox(Inches(left + 0.20), Inches(1.62), Inches(3.25), Inches(1.05))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    
    p_tag = tf.paragraphs[0]
    p_tag.text = tag
    p_tag.font.size = Pt(11)
    p_tag.font.bold = True
    p_tag.font.color.rgb = col
    
    p_val = tf.add_paragraph()
    p_val.text = val
    p_val.font.size = Pt(21)
    p_val.font.bold = True
    p_val.font.color.rgb = C_NAVY
    p_val.space_before = Pt(2)
    
    p_desc = tf.add_paragraph()
    p_desc.text = desc
    p_desc.font.size = Pt(13)
    p_desc.font.color.rgb = C_MUTED
    p_desc.space_before = Pt(2)

# Uncompressed 3-Panel Integrated Heatmap Image (bottom = 7.00")
add_card(s4, 0.8, 2.90, 11.733, 4.10)
heatmap_img = os.path.join(FIG_DIR, 'fig2_horizon_interval_heatmap.png')
add_picture_fit(s4, heatmap_img, 0.9, 3.00, 11.533, 3.90)

# ==============================================================================
# SLIDE 5: Result 1 - Reward Topology & Dynamics - UNCOMPRESSED FIG 1
# ==============================================================================
s5 = prs.slides.add_slide(blank_layout)
set_slide_background(s5, C_WHITE)
add_header(s5, "Result 1: Reward Topology & Control Dynamics",
           "Exponential attractor drives sub-2cm precision; L1 collapses and L2 stagnates", slide_num=5)

# Top: Uncompressed Fig 1 Bar Chart across full width
add_card(s5, 0.8, 1.55, 11.733, 3.55)
fig1_path = os.path.join(FIG_DIR, 'fig1_reward_ablation.png')
add_picture_fit(s5, fig1_path, 0.9, 1.65, 11.533, 3.35)

# Bottom: 3 Clean Minimalist Takeaway Badges (bottom = 7.00")
res_bottom = [
    ("Exponential (Gaussian)", "1.78 cm Error | 62.6% Dwell <2cm",
     "Steep 1cm gradient acts as an attractor, pulling the drone into sub-2cm precision.", C_BLUE),
    ("Quadratic (L2 Norm)", "3.50 cm Error | 31.1% Dwell <2cm",
     "Gradient ∇r = -2e vanishes near origin; drone wanders loosely within corridor.", C_GRAY),
    ("Absolute (L1 Norm)", "14.2 cm Error | 0% Survival",
     "Discontinuous subgradient (±1) causes motor chattering and attitude collapse.", C_RED)
]
for i, (t, s, d, col) in enumerate(res_bottom):
    left = 0.8 + i * 4.05
    add_card(s5, left, 5.25, 3.65, 1.75)
    tb = s5.shapes.add_textbox(Inches(left + 0.22), Inches(5.32), Inches(3.21), Inches(1.60))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = t
    p.font.size = Pt(16.5)
    p.font.bold = True
    p.font.color.rgb = col
    p_s = tf.add_paragraph()
    p_s.text = s
    p_s.font.size = Pt(14)
    p_s.font.bold = True
    p_s.font.color.rgb = C_DARK
    p_d = tf.add_paragraph()
    p_d.text = d
    p_d.font.size = Pt(13.5)
    p_d.font.color.rgb = C_MUTED
    p_d.space_before = Pt(3)

# ==============================================================================
# SLIDE 6: Result 2 - The Golden Preview Window - UNCOMPRESSED FIG 3
# ==============================================================================
s6 = prs.slides.add_slide(blank_layout)
set_slide_background(s6, C_WHITE)
add_header(s6, "Result 2: The Golden Preview Window (0.1s - 0.3s)",
           "Optimal preview horizon matches the physical 150ms time constant of quadrotor attitude tilt", slide_num=6)

# Left: Uncompressed Fig 3 (bottom = 7.00")
add_card(s6, 0.8, 1.55, 7.6, 5.45)
fig3_path = os.path.join(FIG_DIR, 'fig3_total_lookahead_time.png')
add_picture_fit(s6, fig3_path, 0.9, 1.65, 7.4, 5.25)

# Right: Physical Time Match Callout Card (bottom = 7.00")
add_card(s6, 8.6, 1.55, 3.933, 5.45)
tb6_r = s6.shapes.add_textbox(Inches(8.8), Inches(1.75), Inches(3.533), Inches(5.05))
tf6_r = tb6_r.text_frame
tf6_r.word_wrap = True

p = tf6_r.paragraphs[0]
p.text = "Physical Time Match"
p.font.size = Pt(22)
p.font.bold = True
p.font.color.rgb = C_NAVY

stats6 = [
    ("Golden Window (0.1s ~ 0.3s)", "Optimal 1.94cm | 100% Survival",
     "Matches rotational inertia (50ms) + thrust tilt time constant (100ms).", C_GREEN),
    ("Zero Lookahead (T = 0.0s)", "Reactive 2.30cm Error",
     "Tilts only after position error develops; persistent phase lag on corners.", C_GRAY),
    ("Ultra-Long (T > 0.5s)", "Peak Error Spikes to 19.5cm",
     "Over-anticipates distant waypoints prematurely, causing corner overshooting.", C_RED)
]
for t, s, d, col in stats6:
    p = tf6_r.add_paragraph()
    p.text = t
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = col
    p.space_before = Pt(14)
    p_s = tf6_r.add_paragraph()
    p_s.text = s
    p_s.font.size = Pt(14)
    p_s.font.bold = True
    p_s.font.color.rgb = C_DARK
    p_d = tf6_r.add_paragraph()
    p_d.text = d
    p_d.font.size = Pt(13.5)
    p_d.font.color.rgb = C_MUTED

# ==============================================================================
# SLIDE 7: Result 3 - Multi-Trajectory Benchmark - UNCOMPRESSED FIG 4
# ==============================================================================
s7 = prs.slides.add_slide(blank_layout)
set_slide_background(s7, C_WHITE)
add_header(s7, "Result 3: Zero-Shot Generalization Across 7 Trajectories",
           "Trained ONLY on Figure-8; achieves sub-2cm tracking on unseen circular and square paths", slide_num=7)

# Left: Uncompressed Fig 4 (bottom = 7.00")
add_card(s7, 0.8, 1.55, 7.9, 5.45)
fig4_path = os.path.join(FIG_DIR, 'fig4_multi_trajectory_benchmark.png')
add_picture_fit(s7, fig4_path, 0.9, 1.65, 7.7, 5.25)

# Right: Zero-Shot Records Callouts (bottom = 7.00")
add_card(s7, 8.9, 1.55, 3.633, 5.45)
tb7_r = s7.shapes.add_textbox(Inches(9.1), Inches(1.75), Inches(3.233), Inches(5.05))
tf7_r = tb7_r.text_frame
tf7_r.word_wrap = True

p = tf7_r.paragraphs[0]
p.text = "Zero-Shot Records"
p.font.size = Pt(22)
p.font.bold = True
p.font.color.rgb = C_NAVY

badges7 = [
    ("Circle Orbit", "1.71 cm", "70.6% dwell <2cm\nConstant curvature banking", C_BLUE),
    ("Racetrack", "1.70 cm", "70.1% dwell <2cm\nProactive pitch-up braking", C_GREEN),
    ("3D Helix", "1.91 cm", "Coordinated vertical climb + horizontal turn", C_ACCENT),
    ("Speed Stress", "3.49 cm", "+67% speed (T=3s)\nOutperformed baseline by 23%", C_DARK)
]
for title, val, desc, col in badges7:
    p = tf7_r.add_paragraph()
    p.text = f"{title}: {val}"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = col
    p.space_before = Pt(10)
    p_d = tf7_r.add_paragraph()
    p_d.text = desc
    p_d.font.size = Pt(13.5)
    p_d.font.color.rgb = C_MUTED

# ==============================================================================
# SLIDE 8: Result 4 - Flight Telemetry & Proactive Corner Braking (FIG 8 + FIG 6)
# ==============================================================================
s8 = prs.slides.add_slide(blank_layout)
set_slide_background(s8, C_WHITE)
add_header(s8, "Result 4: Flight Telemetry & Proactive Corner Braking",
           "Direct proof of feedforward anticipatory braking on the square racetrack", slide_num=8)

# Left: Fig 8 Racetrack Deceleration Profile (Speed + Path) (bottom = 7.00")
add_card(s8, 0.8, 1.55, 6.7, 5.45)
fig8_path = os.path.join(FIG_DIR, 'fig8_racetrack_braking_dynamics.png')
add_picture_fit(s8, fig8_path, 0.9, 1.65, 6.5, 5.25)

# Right: Fig 6 3D Flight Paths + Video Demo Notice (bottom = 7.00")
add_card(s8, 7.7, 1.55, 4.833, 5.45)
fig6_path = os.path.join(FIG_DIR, 'fig6_3d_flight_paths.png')
add_picture_fit(s8, fig6_path, 7.85, 1.65, 4.533, 3.3)

# Video Demo Box under Fig 6
tb8_bot = s8.shapes.add_textbox(Inches(7.85), Inches(5.05), Inches(4.533), Inches(1.85))
tf8_bot = tb8_bot.text_frame
tf8_bot.word_wrap = True
p = tf8_bot.paragraphs[0]
p.text = "✔ Proactive Braking Dynamics"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = C_GREEN
p1 = tf8_bot.add_paragraph()
p1.text = "Flies at max speed (1.0m/s) on straightaways and decelerates 100ms before each 90° corner."
p1.font.size = Pt(14)
p1.font.color.rgb = C_DARK
p2 = tf8_bot.add_paragraph()
p2.text = "🎥 10.0s Continuous Flight Demo: evaluation_figure_eight_comparison.mp4"
p2.font.size = Pt(13.5)
p2.font.bold = True
p2.font.color.rgb = C_BLUE
p2.space_before = Pt(4)

# Guarantee zero shadow across all shapes on every slide
for slide in prs.slides:
    for shape in slide.shapes:
        disable_shadow(shape)

prs.save(PPTX_PATH)
print(f"Successfully generated clean, minimalist 8-slide deck at: {PPTX_PATH}")
