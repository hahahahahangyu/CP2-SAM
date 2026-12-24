"""NightPatch: SAM vs RobustSAM on one road photograph under nine conditions (Gradio demo).

    python demo/app.py            # then open http://127.0.0.1:7860

1. Open app        - what the app does, and which models are loaded on which device. Start goes on.
2. Upload & prompt - load a photo, click two opposite corners of a box around one pothole (Undo box
                     takes back the last corner), trace the pothole outline with the brush, and pick
                     the conditions and methods. Run segmentation unlocks only when every step is done.
3. Results         - a short conclusion that ranks the methods (Best, Moderate, Worst), every
                     condition x method mask with its IoU against the traced outline, the time per mask,
                     a bar chart and a download of all results.

The pages can only be reached in order, and each page has a Day mode / Night mode switch.
The look (theme, CSS, HTML pieces) is in demo/ui.py.

The app reuses the benchmark code unchanged (scripts/darken.py, scripts/methods.py and,
through demo/effects_worker.py, scripts/degrade.py), so each mask is produced exactly
as in the experiments. It produces none of the reported results.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import cv2

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
# RobustSAM resizes with an antialiased bilinear op that Apple MPS lacks; run just that op on the CPU
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import gradio as gr  # noqa: E402
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import ui  # noqa: E402  (demo/ui.py)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from darken import darken_uint8, load_config  # noqa: E402
from methods import MethodBank, METHODS, WEIGHTS, mean_luma, pick_device, sync  # noqa: E402

DEGRADE_PY = Path(os.environ.get("DEGRADE_PYTHON", REPO / ".venv-degrade" / "bin" / "python"))

CONDITIONS = [  # (label, internal name, kind)
    ("Day", "day", "Original photograph"),
    ("Mild", "mild", "Simulated darkness"),
    ("Medium", "medium", "Simulated darkness"),
    ("Severe", "severe", "Simulated darkness"),
    ("Low light", "rs_brightness", "RobustSAM effect"),
    ("Fog", "rs_fog", "RobustSAM effect"),
    ("Motion blur", "rs_motion_blur", "RobustSAM effect"),
    ("Rain", "rs_rain", "RobustSAM effect"),
    ("Resample blur", "rs_resample_blur", "RobustSAM effect"),
]
METHOD_LABELS = {"sam": "SAM", "clahe": "CLAHE + SAM", "gamma": "Gamma + SAM",
                 "zerodce": "Zero-DCE + SAM", "robustsam": "RobustSAM"}
# Same colours as the report: SAM blue, the three enhancers in greens, RobustSAM orange
METHOD_COLOURS = {"sam": "#257de0", "clahe": "#9ccc65", "gamma": "#00b894",
                  "zerodce": "#00695c", "robustsam": "#f47230"}
LABEL_OF = {c[1]: c[0] for c in CONDITIONS}

# ------------------------------------------------------------------ models (loaded once)
DEVICE = pick_device()
MAX_SIDE = int(os.environ.get("DEMO_MAX_SIDE", 1600))  # longest side of an uploaded photo, in pixels
CFG = load_config()
_avail = [m for m in METHODS if m != "robustsam" or (WEIGHTS / "robustsam_checkpoint_b.pth").exists()]
_t0 = time.time()
BANK = MethodBank(_avail, DEVICE)
LOAD_SEC = time.time() - _t0
EFFECTS_OK = DEGRADE_PY.exists()


def model_rows():
    """(component, ready, text shown when it is missing) for the Models loaded card."""
    return [("SAM ViT-B (sam_b.pt)", True, ""),
            ("RobustSAM-B (robustsam_checkpoint_b.pth)", "robustsam" in _avail, "missing: put the checkpoint in weights/"),
            ("Zero-DCE (Epoch99.pth)", True, ""),
            ("CLAHE, adaptive gamma", True, ""),
            ("Darkness levels (configs/levels.json)", True, ""),
            ("RobustSAM effects (.venv-degrade)", EFFECTS_OK, "missing: the five effects will be skipped")]


# ------------------------------------------------------------------ helpers
def fill_outline(layer_rgba: np.ndarray) -> np.ndarray:
    """Brush strokes -> filled mask. A closed outline is filled; painted areas are kept."""
    drawn = (layer_rgba[..., 3] > 0).astype(np.uint8)
    if drawn.sum() == 0:
        return drawn.astype(bool)
    drawn = cv2.morphologyEx(drawn, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(drawn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(drawn)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def traced_mask(editor_value, shape) -> np.ndarray:
    m = np.zeros(shape[:2], bool)
    if not editor_value:
        return m
    if os.environ.get("DEMO_DEBUG"):
        print({k: (None if v is None else [np.asarray(x).shape for x in v] if isinstance(v, list) else np.asarray(v).shape)
               for k, v in editor_value.items()}, flush=True)
    for layer in editor_value.get("layers") or []:
        if layer is None:
            continue
        layer = np.asarray(layer)
        if layer.shape[:2] != shape[:2]:
            layer = cv2.resize(layer, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        if layer.ndim == 3 and layer.shape[2] == 4:
            m |= fill_outline(layer)
    if not m.any() and editor_value.get("composite") is not None and editor_value.get("background") is not None:
        # some Gradio versions only return the flattened image: take the red brush strokes from it
        comp = np.asarray(editor_value["composite"])[..., :3].astype(int)
        bg = np.asarray(editor_value["background"])[..., :3].astype(int)
        if comp.shape == bg.shape:
            red = (np.abs(comp - bg).sum(2) > 60) & (comp[..., 0] > comp[..., 1] + 60)
            if red.any():
                rgba = np.zeros(comp.shape[:2] + (4,), np.uint8); rgba[red, 3] = 255
                m = fill_outline(rgba)
                if m.shape != shape[:2]:
                    m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return m


def drawn_mask(editor_value, shape) -> np.ndarray:
    """Pixels covered by the brush strokes themselves (before filling), at the photo's size."""
    m = np.zeros(shape[:2], bool)
    for layer in (editor_value or {}).get("layers") or []:
        if layer is None:
            continue
        layer = np.asarray(layer)
        if layer.ndim == 3 and layer.shape[2] == 4:
            if layer.shape[:2] != shape[:2]:
                layer = cv2.resize(layer, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            m |= layer[..., 3] > 0
    return m


def strokes_px(editor_value, shape) -> int:
    """Number of pixels covered by the brush strokes themselves (before filling)."""
    return int(drawn_mask(editor_value, shape).sum())


def outline_closed(gt: np.ndarray, drawn: np.ndarray) -> bool:
    """True when the outline can be filled.

    A closed line encloses pixels that the brush did not touch, however tight it is round the pothole.
    A pothole painted in solidly also counts: its middle is much further from the edge than a line's is.
    """
    if not gt.any():
        return False
    if not drawn.any():  # only the flattened image came back; trust the fill
        return True
    if int((gt & ~drawn).sum()) >= 10:
        return True
    dt = cv2.distanceTransform(drawn.astype(np.uint8), cv2.DIST_L2, 3)[drawn]
    return float(dt.max()) > 2.4 * max(float(np.median(dt)), 0.5)


def draw_box(rgb, box, corner=None):
    img = rgb.copy()
    t = max(2, round(max(img.shape[:2]) / 300))
    if box:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (250, 204, 21), t)
    if corner:
        cv2.circle(img, tuple(map(int, corner)), 3 * t, (250, 204, 21), -1)
    return img


def iou(pred, gt) -> float:
    union = np.logical_or(pred, gt).sum()
    return float(np.logical_and(pred, gt).sum() / union) if union else 0.0


def conditions_for(rgb, key, wanted, tmpdir):
    out = {}
    for _, name, _ in CONDITIONS:
        if name not in wanted:
            continue
        if name == "day":
            out[name] = rgb
        elif name in CFG.levels:
            out[name] = darken_uint8(rgb, name, CFG, key)
    eff = [n for n in wanted if n.startswith("rs_")]
    if eff and EFFECTS_OK:
        src = Path(tmpdir) / "day.png"
        cv2.imwrite(str(src), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        subprocess.run([str(DEGRADE_PY), str(REPO / "demo" / "effects_worker.py"), str(src), key, tmpdir],
                       check=True, capture_output=True)
        for n in eff:
            out[n] = cv2.cvtColor(cv2.imread(str(Path(tmpdir) / f"{n}.png")), cv2.COLOR_BGR2RGB)
    return out


def cell(img, pred, gt, box, crop, size=230):
    x1, y1, x2, y2 = crop
    v = img.astype(np.float32).copy()
    blue = np.array([59, 130, 246], np.float32)
    v[pred] = 0.45 * v[pred] + 0.55 * blue
    v = v.astype(np.uint8)
    cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    t = max(1, round((x2 - x1) / 160))
    cv2.drawContours(v, cnts, -1, (239, 68, 68), t)
    bx1, by1, bx2, by2 = map(int, box)
    cv2.rectangle(v, (bx1, by1), (bx2, by2), (250, 204, 21), t)
    v = v[y1:y2, x1:x2]
    h = round(size * v.shape[0] / v.shape[1])
    return cv2.resize(v, (size, max(h, 1)), interpolation=cv2.INTER_AREA)


def crop_around(box, shape):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    side = max(w, h) * 2.0 + 40
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    H, W = shape[:2]
    a = int(max(0, cx - side / 2)); b = int(min(W, cx + side / 2))
    c = int(max(0, cy - side / 2)); d = int(min(H, cy + side / 2))
    return a, c, b, d


def compose_grid(cells, conds, methods, ious):
    """Rows = conditions, columns = methods, IoU under each cell."""
    from PIL import Image, ImageDraw, ImageFont
    cw = 230
    ch = max(c.shape[0] for c in cells.values())
    lab_w, head_h, foot_h, gap = 150, 40, 26, 10
    W = lab_w + len(methods) * (cw + gap)
    H = head_h + len(conds) * (ch + foot_h + gap)
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    try:
        f = ImageFont.truetype("DejaVuSans.ttf", 15)
        fb = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
        fs = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        f = fb = fs = ImageFont.load_default()
    for j, m in enumerate(methods):
        x = lab_w + j * (cw + gap)
        d.rectangle([x, 12, x + 14, 26], fill=METHOD_COLOURS[m])
        d.text((x + 20, 10), METHOD_LABELS[m], fill="#111827", font=fb)
    kinds = {c[1]: c[2] for c in CONDITIONS}
    for i, c in enumerate(conds):
        y = head_h + i * (ch + foot_h + gap)
        d.text((8, y + ch / 2 - 18), LABEL_OF[c], fill="#111827", font=fb)
        d.text((8, y + ch / 2 + 2), kinds[c], fill="#6b7280", font=fs)
        for j, m in enumerate(methods):
            x = lab_w + j * (cw + gap)
            im = cells[(c, m)]
            canvas.paste(Image.fromarray(im), (x, y))
            d.text((x, y + im.shape[0] + 4), f"IoU {ious[(c, m)]:.2f}", fill="#111827", font=f)
    return np.array(canvas)


def bar_chart(df):
    conds = [c for c in df.condition.unique()]
    methods = [m for m in df.method_key.unique()]
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=110)
    fig.patch.set_alpha(0); ax.set_facecolor("none")  # transparent, so it suits day and night mode
    grey = "#8a93ad"
    width = 0.8 / len(methods)
    for j, m in enumerate(methods):
        vals = [df[(df.condition == c) & (df.method_key == m)].iou.iloc[0] for c in conds]
        ax.bar(np.arange(len(conds)) + (j - (len(methods) - 1) / 2) * width, vals, width * 0.9,
               color=METHOD_COLOURS[m], label=METHOD_LABELS[m])
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylim(0, 1); ax.set_ylabel("IoU", color=grey)
    ax.tick_params(colors=grey)
    ax.grid(axis="y", color=grey, alpha=0.3); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grey)
    leg = ax.legend(ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    for t in leg.get_texts():
        t.set_color(grey)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ callbacks
EMPTY_STATUS = ui.status_html([(False, "Image: not loaded yet"), (False, "Box: not drawn yet"),
                               (False, "Outline: not drawn (trace it in Step 2)"),
                               (False, "Run is locked until every step is done")])


def on_upload(img):
    if img is None:
        return gr.update(), None, None, None
    rgb = np.asarray(img)[..., :3].copy()
    h, w = rgb.shape[:2]
    if max(h, w) > MAX_SIDE:  # large phone photos run out of GPU memory (Zero-DCE works at full size)
        s = MAX_SIDE / max(h, w)
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        gr.Info(f"The photo was resized from {w} x {h} to {rgb.shape[1]} x {rgb.shape[0]} px.")
    editor = {"background": rgb, "layers": [], "composite": rgb}
    return rgb, rgb, editor, None  # show the resized photo so clicks use its pixels


def on_click(orig, state, evt: gr.SelectData):
    if orig is None:
        return gr.update(), state
    x, y = evt.index
    if state is None or state.get("box") is not None or state.get("corner") is None:
        state = {"corner": (x, y), "box": None}
        return draw_box(orig, None, (x, y)), state
    (ax_, ay) = state["corner"]
    box = [min(ax_, x), min(ay, y), max(ax_, x), max(ay, y)]
    if box[2] - box[0] < 4 or box[3] - box[1] < 4:
        gr.Warning("That box is too small; click the opposite corner again.")
        return gr.update(), state
    return draw_box(orig, box), {"corner": None, "box": box, "first": (ax_, ay)}


def undo_box(orig, state):
    """Take back the last corner: a finished box goes back to its first corner, a first corner is removed."""
    if orig is None or not state:
        return gr.update(), state
    if state.get("box"):
        first = state.get("first")
        if first:
            return draw_box(orig, None, first), {"corner": first, "box": None}
    return orig, None


def check_ready(orig, state, editor, conds, methods):
    """Status lines and whether Run segmentation is unlocked. Called after every change on page 2."""
    if orig is None:
        return EMPTY_STATUS, gr.update(interactive=False)
    box = state.get("box") if state else None
    corner = state.get("corner") if state else None
    gt = traced_mask(editor, orig.shape)
    closed = outline_closed(gt, drawn_mask(editor, orig.shape))
    lines = [(True, f"Image: {orig.shape[1]} x {orig.shape[0]} px"),
             (bool(box), f"Box: {box}" if box else
              "Box: first corner placed, click the opposite corner" if corner else "Box: not drawn yet"),
             (closed, f"Outline: closed and filled, {int(gt.sum()):,} px" if closed else
              "Outline: not closed yet, draw it all the way round" if gt.any() else "Outline: not drawn (trace it in Step 2)")]
    ok = bool(box) and closed and bool(conds) and bool(methods)
    if ok:
        lines.append((True, f"Ready to run {len(conds)} x {len(methods)} = {len(conds) * len(methods)} masks"))
    elif not conds or not methods:
        lines.append((False, "Pick at least one condition and one method"))
    else:
        lines.append((False, "Run is locked until every step is done"))
    return ui.status_html(lines), gr.update(interactive=ok)


def run(orig, state, editor, conds, methods, progress=gr.Progress(), key=None):
    box = state["box"]
    gt = traced_mask(editor, orig.shape)
    if not gt.any():
        raise gr.Error("Trace the pothole outline on the right before running: it is needed to compute the IoU.")
    if not outline_closed(gt, drawn_mask(editor, orig.shape)):
        raise gr.Error("The outline is not closed. Draw it all the way round the pothole, so that it can be filled.")
    # Seeds for the noise and effects come from the photo itself, so the same photo always gives the
    # same degraded images. verify_demo.py passes the benchmark image name instead.
    key = key or hashlib.sha1(orig.tobytes()).hexdigest()[:12] + ".png"
    conds = [c[1] for c in CONDITIONS if c[0] in conds]
    methods = [m for m in METHODS if METHOD_LABELS[m] in methods and m in _avail]
    with tempfile.TemporaryDirectory() as tmp:
        progress(0, desc="Making the degraded images")
        imgs = conditions_for(orig, key, set(conds), tmp)
    conds = [c for c in conds if c in imgs]
    crop = crop_around(box, orig.shape)
    rows, cells, ious, masks = [], {}, {}, {}
    total = len(conds) * len(methods)
    k = 0
    for c in conds:
        for m in methods:
            k += 1
            progress(k / total, desc=f"{LABEL_OF[c]}: {METHOD_LABELS[m]}")
            enh, seg = BANK.parts(m)
            sync(DEVICE); a = time.perf_counter()
            x = enh(imgs[c])
            sync(DEVICE); b = time.perf_counter()
            pred = seg.boxes(x, [box])[0]
            sync(DEVICE); e = time.perf_counter()
            if pred.shape != gt.shape:
                pred = cv2.resize(pred.astype(np.uint8), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            v = iou(pred, gt)
            ious[(c, m)] = v
            masks[(c, m)] = pred
            cells[(c, m)] = cell(imgs[c], pred, gt, box, crop)
            rows.append({"condition": LABEL_OF[c], "method": METHOD_LABELS[m], "method_key": m, "iou": round(v, 4),
                         "empty": not pred.any(), "pred_px": int(pred.sum()), "gt_px": int(gt.sum()),
                         "luma_in": round(mean_luma(imgs[c]), 3), "sec_enhance": round(b - a, 4),
                         "sec_segment": round(e - b, 4)})
    df = pd.DataFrame(rows)
    grid = compose_grid(cells, conds, methods, ious)
    # summary
    lines = [f"Traced outline: {int(gt.sum()):,} px; box {box}."]
    if "Day" in set(df.condition):
        day = df[df.condition == "Day"].set_index("method").iou
        drops = (df.set_index("method").iou - day.reindex(df.method).values).groupby([df.method.values, df.condition.values]).min()
        (mname, cname), dv = drops.idxmin(), drops.min()
        lines.append(f"Largest drop from Day: {mname} under {cname} ({dv:+.2f}).")
    n_empty = int(df["empty"].sum())
    if n_empty:
        lines.append(f"Empty masks: {n_empty} ({', '.join(sorted(set(df[df['empty']].method)))}).")
    times = (df.assign(sec=df.sec_enhance + df.sec_segment).groupby("method", sort=False).sec.mean()
             .round(3).reset_index().rename(columns={"method": "Method", "sec": "Time per mask (s)"}))
    lines.append(f"\nTotal: {len(df)} masks in {(df.sec_enhance + df.sec_segment).sum():.1f} s on {DEVICE}.")
    # download
    out_zip = Path(tempfile.mkdtemp()) / f"{Path(key).stem}_results.zip"
    with zipfile.ZipFile(out_zip, "w") as z:
        z.writestr("results.csv", df.drop(columns="method_key").to_csv(index=False))
        for (c, m), pm in masks.items():
            ok, buf = cv2.imencode(".png", pm.astype(np.uint8) * 255)
            z.writestr(f"masks/{c}_{m}.png", buf.tobytes())
        ok, buf = cv2.imencode(".png", gt.astype(np.uint8) * 255)
        z.writestr("traced_outline.png", buf.tobytes())
    return (grid, "\n".join(lines), times, bar_chart(df), str(out_zip),
            ui.conclusion_html(df, METHOD_LABELS, METHOD_COLOURS))


# ------------------------------------------------------------------ layout
ALL_CONDS = [c[0] for c in CONDITIONS]
ALL_METHS = [METHOD_LABELS[m] for m in _avail]


def go(page):
    """Show one page; the step bar follows. Pages are reached only through the buttons.

    The pages stay in the browser and are only hidden (CSS), so the photo, the box and the traced
    outline are still there when the user goes back from the results.
    """
    return [gr.update(elem_classes=["np-page"] if page == k else ["np-page", "np-off"]) for k in range(3)] + \
        [ui.stepper_html(page)]


with gr.Blocks(title="NightPatch", theme=ui.THEME, css=ui.CSS, head=ui.HEAD, js=ui.LOAD_JS) as demo:
    orig_s, box_s = gr.State(None), gr.State(None)
    with gr.Row(elem_id="np-header", equal_height=True):
        gr.HTML(ui.LOGO_HTML)
        stepper = gr.HTML(ui.stepper_html(0))
        theme_btn = gr.Button("Day mode", elem_id="np-theme", size="sm", scale=0, min_width=130)

    # 1. Open app
    with gr.Column(elem_classes=["np-page"]) as page1:
        gr.HTML(ui.HERO_HTML)
        with gr.Row():
            with gr.Column(scale=3):
                gr.HTML(ui.ABOUT_HTML)
                gr.HTML(ui.HOW_HTML)
            with gr.Column(scale=2, elem_classes="np-card"):
                gr.HTML(ui.models_html(model_rows(), DEVICE, LOAD_SEC))
                start = gr.Button("Start  →", variant="primary", size="lg")

    # 2. Upload & prompt
    with gr.Column(elem_classes=["np-page", "np-off"]) as page2:
        with gr.Row():
            with gr.Column(scale=4, elem_classes="np-card"):
                gr.HTML(ui.stephead(1, "Load a photo, then draw a box", "Click two opposite corners around one pothole."))
                img_in = gr.Image(show_label=False, type="numpy", sources=["upload", "clipboard"], height=400)
                with gr.Row():
                    undo_btn = gr.Button("↶  Undo box", size="sm")
                    clear_img_btn = gr.Button("Clear image", size="sm")
                gr.HTML(ui.EXAMPLE_BOX)
            with gr.Column(scale=4, elem_classes="np-card"):
                gr.HTML(ui.stephead(2, "Trace the pothole outline", "Draw a closed line all the way round it with the brush."))
                editor = gr.ImageEditor(show_label=False, elem_id="np-editor", type="numpy", sources=[], transforms=[], height=400,
                                        layers=False, brush=gr.Brush(colors=["#ef4444"], default_color="#ef4444",
                                                                     default_size=3, color_mode="fixed"),
                                        eraser=gr.Eraser(default_size=12))
                recheck = gr.Button("Check outline", elem_id="np-recheck", elem_classes="np-hidden")
                gr.HTML(ui.EXAMPLE_OUTLINE)
            with gr.Column(scale=3, elem_classes="np-card"):
                gr.HTML(ui.stephead(3, "Choose what to run"))
                conds_in = gr.CheckboxGroup(ALL_CONDS, value=ALL_CONDS, label=f"Conditions ({len(ALL_CONDS)})")
                meths_in = gr.CheckboxGroup(ALL_METHS, value=ALL_METHS, label=f"Methods ({len(ALL_METHS)})")
                status = gr.HTML(EMPTY_STATUS)
                with gr.Row():
                    run_btn = gr.Button("Run segmentation", variant="primary", interactive=False, scale=2)
                    reset_btn = gr.Button("Reset options", scale=1)

    # 3. Results
    with gr.Column(elem_classes=["np-page", "np-off"]) as page3:
        with gr.Row(elem_classes="np-card"):
            with gr.Column(scale=5):
                conclusion = gr.HTML()
            with gr.Column(scale=2, min_width=240, elem_classes="np-actions"):
                edit_btn = gr.Button("Edit conditions / methods")
                again = gr.Button("Try another photo", variant="primary")
        with gr.Row():
            with gr.Column(scale=4, elem_classes="np-card"):
                gr.HTML('<h3 class="np-h" style="font-size:17px">Masks under every condition <span style="font-family:'
                        'Inter,sans-serif;font-weight:400;font-size:13px;color:var(--np-muted)">blue: mask · red: your '
                        'outline · yellow: box · IoU under each image</span></h3>')
                grid_out = gr.Image(show_label=False, interactive=False, show_download_button=True)
            with gr.Column(scale=2, elem_classes="np-card"):
                gr.HTML('<h3 class="np-h" style="font-size:17px">Run details</h3>')
                summary = gr.Markdown()
                times_out = gr.Dataframe(label="Time per mask on this device", interactive=False)
                dl = gr.File(label="Download results (CSV + masks)")
        with gr.Column(elem_classes="np-card"):
            gr.HTML('<h3 class="np-h" style="font-size:17px">IoU by condition and method</h3>')
            chart = gr.Plot(show_label=False)

    pages = [page1, page2, page3, stepper]
    ready_in, ready_out = [orig_s, box_s, editor, conds_in, meths_in], [status, run_btn]
    theme_btn.click(None, None, None, js=ui.TOGGLE_JS)
    start.click(lambda: go(1), None, pages, show_progress="hidden")
    img_in.upload(on_upload, img_in, [img_in, orig_s, editor, box_s]).then(check_ready, ready_in, ready_out, show_progress="hidden")
    img_in.select(on_click, [orig_s, box_s], [img_in, box_s]).then(check_ready, ready_in, ready_out, show_progress="hidden")
    undo_btn.click(undo_box, [orig_s, box_s], [img_in, box_s]).then(check_ready, ready_in, ready_out, show_progress="hidden")
    # The editor uploads its layers a moment after a stroke ends (and after an erase), so the status
    # and the Run button follow the outline as soon as it arrives.
    editor.change(check_ready, ready_in, ready_out, show_progress="hidden")
    # After each brush or eraser stroke the page presses a hidden button (ui.LOAD_JS), which sends the
    # editor's current layers, so the status and the Run button follow the outline right away.
    recheck.click(check_ready, ready_in, ready_out, show_progress="hidden")
    conds_in.change(check_ready, ready_in, ready_out, show_progress="hidden")
    meths_in.change(check_ready, ready_in, ready_out, show_progress="hidden")

    def clear_image():
        return None, None, None, None

    clear_img_btn.click(clear_image, None, [img_in, editor, orig_s, box_s], show_progress="hidden").then(
        check_ready, ready_in, ready_out, show_progress="hidden")
    reset_btn.click(lambda: (ALL_CONDS, ALL_METHS), None, [conds_in, meths_in])
    run_btn.click(run, [orig_s, box_s, editor, conds_in, meths_in],
                  [grid_out, summary, times_out, chart, dl, conclusion], show_progress_on=[status]).success(
        lambda: go(2), None, pages, show_progress="hidden")
    edit_btn.click(lambda: go(1), None, pages, show_progress="hidden")
    again.click(lambda: go(1), None, pages, show_progress="hidden").then(
        lambda: (None, None, None, None, ALL_CONDS, ALL_METHS), None,
        [img_in, editor, orig_s, box_s, conds_in, meths_in], show_progress="hidden").then(
        check_ready, ready_in, ready_out, show_progress="hidden")

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)))
