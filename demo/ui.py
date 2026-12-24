"""Look of the NightPatch demo: theme, CSS and the small HTML pieces used by demo/app.py.

Night mode is Gradio's own dark mode (the `dark` class on <body>); day mode is the light theme.
The app starts in night mode and the button in the header switches between the two on every page.
"""
from __future__ import annotations

import base64
from pathlib import Path

import gradio as gr

ASSETS = Path(__file__).resolve().parent / "assets"


def _data_uri(name: str) -> str:
    kind = "png" if name.endswith(".png") else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode((ASSETS / name).read_bytes()).decode()


LOGO_NIGHT, LOGO_DAY = _data_uri("logo_night.png"), _data_uri("logo_day.png")
EX_BOX, EX_OUTLINE = _data_uri("example_box.jpg"), _data_uri("example_outline.jpg")

# ------------------------------------------------------------------ Gradio theme (day value, then night value)
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#f4f6fb", body_background_fill_dark="#05070e",
    body_text_color="#1f2738", body_text_color_dark="#dfe4f2",
    body_text_color_subdued="#56617a", body_text_color_subdued_dark="#8a93ad",
    background_fill_primary="#ffffff", background_fill_primary_dark="#0a0f1d",
    background_fill_secondary="#f3f5fa", background_fill_secondary_dark="#070b16",
    block_background_fill="#ffffff", block_background_fill_dark="#0a0f1d",
    block_border_color="#e1e6f0", block_border_color_dark="#192136",
    block_label_background_fill="#f3f5fa", block_label_background_fill_dark="#070b16",
    block_label_text_color="#3e485f", block_label_text_color_dark="#b8c0d6",
    block_title_text_color="#1f2738", block_title_text_color_dark="#dfe4f2",
    border_color_primary="#d3dae8", border_color_primary_dark="#212b44",
    input_background_fill="#ffffff", input_background_fill_dark="#070b16",
    button_primary_background_fill="#2f4be6", button_primary_background_fill_dark="#3b56f5",
    button_primary_background_fill_hover="#2239c4", button_primary_background_fill_hover_dark="#2c45d8",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    button_primary_border_color="#2f4be6", button_primary_border_color_dark="#3b56f5",
    button_secondary_background_fill="#ffffff", button_secondary_background_fill_dark="#0a0f1d",
    button_secondary_background_fill_hover="#e5eaf3", button_secondary_background_fill_hover_dark="#151c30",
    button_secondary_border_color="#bfc9dd", button_secondary_border_color_dark="#2b3754",
    button_secondary_text_color="#1f2738", button_secondary_text_color_dark="#dfe4f2",
    button_large_radius="12px", button_small_radius="10px",
    button_border_width="1px", button_border_width_dark="1px",
    checkbox_label_border_width="1px", checkbox_label_border_width_dark="1px",
    checkbox_label_background_fill="#ffffff", checkbox_label_background_fill_dark="#0a0f1d",
    checkbox_label_background_fill_selected="#e9eeff", checkbox_label_background_fill_selected_dark="#111a3d",
    checkbox_label_border_color="#bfc9dd", checkbox_label_border_color_dark="#2b3754",
    checkbox_label_border_color_selected="#3352f0", checkbox_label_border_color_selected_dark="#4f6bff",
    checkbox_label_text_color_selected="#1d36b8", checkbox_label_text_color_selected_dark="#ccd5ff",
    checkbox_background_color_selected="#3352f0", checkbox_background_color_selected_dark="#4f6bff",
    checkbox_border_color_selected="#3352f0", checkbox_border_color_selected_dark="#4f6bff",
    color_accent_soft="#e9eeff", color_accent_soft_dark="#111a3d",
)

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700'
        '&family=Instrument+Serif:ital@1&display=swap" rel="stylesheet">')

LOAD_JS = """() => {
  document.body.classList.add('dark');  // start in night mode
  // After a stroke in the outline editor ends, press the hidden "Check outline" button so the
  // server sees the new outline (the editor itself only sends it when another event needs it).
  let t = null;
  document.addEventListener('pointerup', (e) => {
    if (!e.target.closest || !e.target.closest('#np-editor')) return;
    clearTimeout(t);
    t = setTimeout(() => { const b = document.getElementById('np-recheck'); if (b) b.click(); }, 350);
  }, true);
}"""
TOGGLE_JS = """() => {
  const night = document.body.classList.toggle('dark');
  const b = document.getElementById('np-theme');
  if (b) b.textContent = night ? 'Day mode' : 'Night mode';
}"""

CSS = """
:root{--np-bg:#f4f6fb;--np-card:#ffffff;--np-inner:#f3f5fa;--np-line:#e1e6f0;--np-line2:#d3dae8;
 --np-strong:#0a0f1f;--np-text:#1f2738;--np-text2:#3e485f;--np-muted:#56617a;--np-accent:#3352f0;
 --np-acct:#2442d6;--np-accbg:#e9eeff;--np-ok:#16a34a;--np-okbg:#ecf8f1;--np-okline:#9bd5b3;--np-oktext:#15803d;
 --np-warn:#8a5a00;--np-warnbg:#fff4d6;--np-bad:#b42318;--np-badline:#f2b8b5;--np-track:#e5eaf3;
 --np-glow:rgba(51,82,240,.14)}
.dark{--np-bg:#05070e;--np-card:#0a0f1d;--np-inner:#070b16;--np-line:#192136;--np-line2:#212b44;
 --np-strong:#f5f7ff;--np-text:#dfe4f2;--np-text2:#b8c0d6;--np-muted:#8a93ad;--np-accent:#4f6bff;
 --np-acct:#9fb0ff;--np-accbg:#111a3d;--np-ok:#22c55e;--np-okbg:#0b1712;--np-okline:#1d5e40;--np-oktext:#86efac;
 --np-warn:#fcd34d;--np-warnbg:#2b2108;--np-bad:#fca5a5;--np-badline:#6b1f24;--np-track:#151c30;
 --np-glow:rgba(79,107,255,.28)}
body,gradio-app{transition:background-color .35s ease}
.gradio-container{max-width:min(1680px,100%) !important;width:100% !important;margin:0 auto !important;padding-left:clamp(12px,3vw,40px) !important;padding-right:clamp(12px,3vw,40px) !important}
footer{display:none !important}
.np-hidden{display:none !important}
.np-off{display:none !important}
.np-h{font-family:'Space Grotesk',Inter,sans-serif;color:var(--np-strong);margin:0;letter-spacing:-.3px}
.np-kicker{margin:0 0 6px;font-size:12px;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;color:var(--np-muted)}
#np-header{align-items:center;border-bottom:1px solid var(--np-line);padding:6px 4px 14px;margin-bottom:6px}
#np-header{flex-wrap:wrap !important;gap:12px !important}
#np-header > div{min-width:0}
#np-header > div:first-child{flex:0 0 220px !important;min-width:190px !important;width:220px !important}
#np-header > div:nth-child(2){flex:1 1 420px !important}
.np-step{white-space:nowrap}
.np-logo img{display:block;height:40px;width:auto}
.np-logo .np-day{display:block}.np-logo .np-night{display:none}
.dark .np-logo .np-day{display:none}.dark .np-logo .np-night{display:block}
.np-steps{list-style:none;margin:0;padding:0;display:flex;flex-wrap:wrap;gap:8px;justify-content:flex-end;align-items:center}
.np-step{display:flex;align-items:center;gap:10px;padding:7px 16px 7px 8px;border-radius:999px;border:1px solid var(--np-line2);color:var(--np-muted);font-size:14px}
.np-step b{width:26px;height:26px;border-radius:50%;border:1px solid var(--np-line2);display:grid;place-items:center;font-size:13px;font-weight:600}
.np-step.now{border-color:var(--np-accent);background:var(--np-accbg);color:var(--np-acct);font-weight:600}
.np-step.now b{background:var(--np-accent);border-color:var(--np-accent);color:#fff}
.np-step.done{border-color:var(--np-okline);background:var(--np-okbg);color:var(--np-oktext)}
.np-step.done b{background:var(--np-ok);border-color:var(--np-ok);color:#fff}
.np-arrow{color:var(--np-line2)}
#np-theme{min-height:44px;border-radius:999px !important;font-weight:600}
button.secondary{font-weight:600}
.np-page{animation:np-in .45s cubic-bezier(.2,.7,.2,1)}
@keyframes np-in{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion: reduce){.np-page{animation:none}body,gradio-app{transition:none}}
.np-card{background:var(--np-card) !important;border:1px solid var(--np-line) !important;border-radius:18px !important;padding:20px !important}
.np-hero{position:relative;overflow:hidden;border-radius:20px;padding:36px 40px;background:var(--np-card);border:1px solid var(--np-line)}
.np-hero > *{position:relative}
.np-hero .np-glow{position:absolute;right:-120px;top:-160px;width:620px;height:520px;border-radius:50%;background:radial-gradient(closest-side,var(--np-glow),transparent)}
.np-hero svg{position:absolute;right:0;top:0}
.np-hero h1{font-size:40px;line-height:1.15;max-width:820px;margin:0 0 12px}
.np-hero em{font-family:'Instrument Serif',Georgia,serif;font-weight:400;color:var(--np-acct)}
.np-hero p{margin:0;max-width:780px;color:var(--np-text2);font-size:16px}
.np-hero .np-kicker{color:var(--np-acct)}
.np-box{border-radius:18px;padding:26px 30px;background:var(--np-card);border:1px solid var(--np-line);color:var(--np-text2)}
.np-box h2{font-size:22px;margin-bottom:12px}
.np-how{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
@media (max-width:700px){.np-how{grid-template-columns:minmax(0,1fr)}}
.np-how div{display:flex;gap:14px;padding:14px;border-radius:14px;background:var(--np-inner);border:1px solid var(--np-line)}
.np-num{flex:none;width:32px;height:32px;border-radius:10px;background:var(--np-accbg);color:var(--np-acct);font-weight:700;display:grid;place-items:center}
.np-models{border:1px solid var(--np-line);border-radius:12px;overflow:hidden}
.np-models div{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:11px 14px;border-top:1px solid var(--np-line);font-size:14px;color:var(--np-text)}
.np-models div:first-child{border-top:0}
.np-pill{flex:none;padding:3px 10px;border-radius:999px;font-weight:600;font-size:12.5px;background:var(--np-okbg);color:var(--np-oktext)}
.np-pill.miss{background:var(--np-warnbg);color:var(--np-warn);text-align:right}
.np-stephead{display:flex;align-items:center;gap:12px}
.np-stephead .np-num{width:34px;height:34px;background:var(--np-accent);color:#fff;font-size:16px}
.np-stephead h2{font-size:19px}
.np-stephead p{margin:0;font-size:13.5px;color:var(--np-text2)}
.np-example{display:flex;gap:12px;align-items:center;font-size:13.5px;color:var(--np-text2)}
.np-example img{width:46%;aspect-ratio:8/5;object-fit:cover;border-radius:10px;border:1px solid var(--np-line)}
.np-status{border-radius:12px;background:var(--np-inner);border:1px solid var(--np-line);padding:12px 14px;display:flex;flex-direction:column;gap:7px;font-size:13.5px}
.np-sline{display:flex;gap:10px;align-items:flex-start;color:var(--np-text)}
.np-sline.bad{color:var(--np-warn)}
.np-sline svg{flex:none;margin-top:3px}
.np-concl h2{font-size:24px;margin-bottom:8px}
.np-concl > p{margin:0;color:var(--np-text2);max-width:780px}
.np-tiers{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:18px}
@media (max-width:800px){.np-tiers{grid-template-columns:minmax(0,1fr)}}
.np-tier{border-radius:14px;padding:16px;background:var(--np-inner);border:1px solid var(--np-line2)}
.np-tier.best{border-color:var(--np-okline)}.np-tier.worst{border-color:var(--np-badline)}
.np-tier .np-kicker{font-size:13px}
.np-tier.best .np-kicker{color:var(--np-oktext)}.np-tier.mid .np-kicker{color:var(--np-acct)}.np-tier.worst .np-kicker{color:var(--np-bad)}
.np-row{margin-bottom:10px;font-size:14px}
.np-row > div:first-child{display:flex;justify-content:space-between;color:var(--np-text)}
.np-row b{color:var(--np-strong)}
.np-bar{height:8px;border-radius:4px;background:var(--np-track);margin-top:5px}
.np-bar i{display:block;height:8px;border-radius:4px}
.np-row small{display:block;margin-top:4px;color:var(--np-warn);font-size:12.5px}
.np-actions{justify-content:flex-end;align-content:flex-start;gap:10px}
@media (max-width:700px){
 .np-hero{padding:24px}.np-hero h1{font-size:28px}.np-hero svg,.np-hero .np-glow{display:none}
 .np-steps{justify-content:flex-start}.np-step{padding:5px 12px 5px 6px;font-size:13px}.np-arrow{display:none}
 .np-box{padding:20px}.np-example img{width:40%}}
"""

# ------------------------------------------------------------------ HTML pieces
LOGO_HTML = (f'<div class="np-logo"><img class="np-night" src="{LOGO_NIGHT}" alt="NightPatch">'
             f'<img class="np-day" src="{LOGO_DAY}" alt="NightPatch"></div>')

_TICK = ('<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7" fill="var(--np-ok)"></circle>'
         '<path d="M4.5 8.3l2.2 2.2L11.5 5.7" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round"></path></svg>')
_WARN = ('<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7" fill="var(--np-warnbg)" '
         'stroke="var(--np-warn)"></circle><path d="M8 4.5v4.2M8 11.2v.3" stroke="var(--np-warn)" stroke-width="1.8" '
         'stroke-linecap="round"></path></svg>')
_CHECK = ('<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M3 7.5l2.5 2.5L11 4.5" fill="none" '
          'stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path></svg>')
_ARROW = ('<svg class="np-arrow" width="18" height="10" viewBox="0 0 18 10" aria-hidden="true"><path d="M1 5h14M11 1l4 4-4 4" '
          'fill="none" stroke="currentColor" stroke-width="1.6"></path></svg>')


def stepper_html(at: int) -> str:
    items = []
    for i, label in enumerate(["Open app", "Upload & prompt", "Results"]):
        cls = "now" if i == at else "done" if i < at else ""
        mark = _CHECK if i < at else str(i + 1)
        cur = ' aria-current="step"' if i == at else ""
        items.append(f'<li class="np-step {cls}"{cur}><b>{mark}</b>{label}</li>' + (f"<li>{_ARROW}</li>" if i < 2 else ""))
    return f'<ol class="np-steps" aria-label="Progress">{"".join(items)}</ol>'


HERO_HTML = """<section class="np-hero"><div class="np-glow" aria-hidden="true"></div>
<svg width="560" height="260" viewBox="0 0 560 260" aria-hidden="true"><path d="M60 250C190 210 250 60 560 30" fill="none"
 stroke="var(--np-accent)" stroke-opacity=".45" stroke-width="1.5"></path><path d="M120 260C240 220 300 100 560 80" fill="none"
 stroke="var(--np-accent)" stroke-opacity=".3" stroke-width="1.2"></path><path d="M200 260C300 230 360 150 560 135" fill="none"
 stroke="var(--np-accent)" stroke-opacity=".2"></path><path d="M492 40a18 18 0 1 0 14 29a15 15 0 0 1-14-29z" fill="#fde68a"
 fill-opacity=".85"></path></svg>
<p class="np-kicker">Capstone demo</p>
<h1 class="np-h">Pothole Segmentation <em>in the Dark</em>: SAM vs RobustSAM</h1>
<p>Upload a road photo, draw a box around one pothole and trace its outline. The app darkens and degrades the photo,
runs every method and compares each mask with your outline.</p></section>"""

ABOUT_HTML = """<section class="np-box"><h2 class="np-h">About</h2><p style="margin:0">This app tests how two promptable
segmentation models outline a pothole when the photograph is dark or degraded. <b>Five methods</b> receive the same box
prompt: SAM, CLAHE + SAM, adaptive gamma + SAM, Zero-DCE + SAM and RobustSAM. <b>Nine conditions</b> are applied: the
original photo, three calibrated darkness levels (Mild, Medium, Severe) and RobustSAM's own low light, fog, motion blur,
rain and resample blur.</p></section>"""

HOW_HTML = """<section class="np-box"><h2 class="np-h">How to use it</h2><div class="np-how">
<div><span class="np-num">1</span><span>Open <b>Upload</b> and load a road photograph.</span></div>
<div><span class="np-num">2</span><span>Click two opposite corners of a box around one pothole.</span></div>
<div><span class="np-num">3</span><span>Trace the pothole's outline with the brush on the right; a closed outline is filled.</span></div>
<div><span class="np-num">4</span><span>Press <b>Run segmentation</b>. Each mask is scored by its IoU with your outline.</span></div>
</div></section>"""


def models_html(rows, device: str, load_sec: float) -> str:
    """rows: (component, ready, text shown when missing)."""
    lines = "".join(f'<div><span>{name}</span><span class="np-pill">ready</span></div>' if ok else
                    f'<div><span>{name}</span><span class="np-pill miss">{miss}</span></div>' for name, ok, miss in rows)
    return (f'<h2 class="np-h" style="font-size:22px">Models loaded</h2>'
            f'<p style="margin:4px 0 14px;color:var(--np-muted);font-size:14px">Device: <b style="color:var(--np-text)">'
            f'{device}</b> (models loaded in {load_sec:.1f} s)</p><div class="np-models">{lines}</div>')


def stephead(n: int, title: str, sub: str = "") -> str:
    s = f"<p>{sub}</p>" if sub else ""
    return f'<div class="np-stephead"><span class="np-num">{n}</span><div><h2 class="np-h">{title}</h2>{s}</div></div>'


EXAMPLE_BOX = (f'<p class="np-kicker">Example of a finished box</p><div class="np-example"><img src="{EX_BOX}" '
               'alt="Close-up example: a yellow box drawn tightly around a pothole"><span>The yellow box sits tight '
               'around <b>one</b> pothole, with a small margin.</span></div>')
EXAMPLE_OUTLINE = (f'<p class="np-kicker">Example of a finished outline</p><div class="np-example"><img src="{EX_OUTLINE}" '
                   'alt="Close-up example: a red closed outline traced along the edge of a pothole"><span>The red line '
                   "follows the pothole's edge and is <b>closed</b>, so it can be filled.</span></div>")


def status_html(lines) -> str:
    """lines: (done, text)."""
    body = "".join(f'<div class="np-sline {"ok" if ok else "bad"}">{_TICK if ok else _WARN}<span>{t}</span></div>'
                   for ok, t in lines)
    return f'<div class="np-status" role="status"><p class="np-kicker">Status</p>{body}</div>'


def _join(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def conclusion_html(df, labels: dict, colours: dict) -> str:
    """Rank the methods of one run by mean IoU over the conditions that were run: Best, Moderate, Worst."""
    conds = list(dict.fromkeys(df.condition))
    mean = df.groupby("method_key", sort=False).iou.mean().sort_values(ascending=False)
    keys = list(mean.index)

    def row(m):
        sub = df[df.method_key == m]
        empty = list(sub[sub["empty"]].condition)
        note = f"<small>Empty mask at {_join(empty)}</small>" if empty else ""
        v = mean[m]
        return (f'<div class="np-row"><div><b>{labels[m]}</b><span>{v:.2f}</span></div><div class="np-bar">'
                f'<i style="width:{max(v, 0) * 100:.0f}%;background:{colours[m]}"></i></div>{note}</div>')

    def tier(cls, name, ms):
        return f'<div class="np-tier {cls}"><p class="np-kicker">{name}</p>{"".join(row(m) for m in ms)}</div>'

    span = f"Ranked by mean IoU over {_join(conds)}."
    if len(keys) == 1:
        title = f"Only {labels[keys[0]]} was run"
        tiers = tier("best", "Result", keys)
        return (f'<div class="np-concl"><p class="np-kicker" style="color:var(--np-acct)">Conclusion for this photo</p>'
                f'<h2 class="np-h">{title}</h2><p>{span} Pick more methods to compare them.</p>'
                f'<div class="np-tiers" style="grid-template-columns:minmax(0,1fr)">{tiers}</div></div>')
    top, low = mean.iloc[0], mean.iloc[-1]
    best = [m for m in keys if abs(mean[m] - top) < 0.005]
    worst = [m for m in keys if abs(mean[m] - low) < 0.005 and m not in best]
    mid = [m for m in keys if m not in best and m not in worst]
    if not worst:
        title = "All the methods scored about the same"
    else:
        title = f"{_join(labels[m] for m in best)} did best; {_join(labels[m] for m in worst)} did worst"
    extra = ""
    w = worst[0] if worst else None
    if w is not None:
        sub = df[df.method_key == w]
        empty = list(sub[sub["empty"]].condition)
        if "Day" in conds:
            day = df[df.condition == "Day"].set_index("method_key").iou
            if day.idxmax() == w and day.max() > mean[w] + 0.05:
                extra = f" {labels[w]} gave the closest mask in daylight ({day.max():.2f}), but its mean is pulled down by the other conditions."
        if empty:
            extra += f" {labels[w]} returned an empty mask under {_join(empty)}."
    tiers = tier("best", "Best", best) + (tier("mid", "Moderate", mid) if mid else "") + (tier("worst", "Worst", worst) if worst else "")
    cols = sum(bool(x) for x in (best, mid, worst))
    return (f'<div class="np-concl"><p class="np-kicker" style="color:var(--np-acct)">Conclusion for this photo</p>'
            f'<h2 class="np-h">{title}</h2><p>{span}{extra}</p>'
            f'<div class="np-tiers" style="grid-template-columns:repeat({cols},minmax(0,1fr))">{tiers}</div></div>')
