"""
Turn a simulation run into a readable HTML report.

Usage:
    python visualize.py                         # most recent folder in results/
    python visualize.py results/run_<date>_<time>

Writes report.html into the run folder. The page is self-contained (charts are
inline SVG, no internet needed). Hover over any bar to see its exact count.
"""

import glob
import html
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from columns import COLUMNS
from simulate import OUTCOMES

BAR = "var(--series-1)"
W, H = 640, 220                       # chart size in px
ML, MR, MT, MB = 56, 16, 26, 40       # margins


def esc(s):
    return html.escape(str(s))


def fmt(v):
    """Short, readable number."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    v = float(v)
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e5 or a < 1e-3:
        mant, ex = f"{v:.3e}".split("e")
        return f"{float(mant):g}*10^({int(ex)})"
    if a >= 100:
        return f"{v:,.1f}"
    return f"{v:.4g}"


def nice_ticks(lo, hi, k=5):
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / k
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    start = math.ceil(lo / step) * step
    ticks = []
    t = start
    while t <= hi + 1e-12 * abs(hi):
        ticks.append(round(t, 12))
        t += step
    return ticks


# ---------------------------------------------------------------------------
# Charts (inline SVG)
# ---------------------------------------------------------------------------

def bar_chart(labels, counts, total):
    """Horizontal bars: one row per label, count and percent written at the bar end."""
    row_h, gap = 26, 6
    label_w = max(110, 8 * max(len(str(l)) for l in labels) + 12)
    plot_w = W - label_w - 120
    h = len(labels) * (row_h + gap) + 8
    mx = max(counts) if counts and max(counts) > 0 else 1
    out = [f'<svg viewBox="0 0 {W} {h}" width="100%" role="img" class="chart">']
    for i, (lab, cnt) in enumerate(zip(labels, counts)):
        y = 4 + i * (row_h + gap)
        w = 0 if cnt == 0 else max(2, plot_w * cnt / mx)
        pct = 100 * cnt / total if total else 0
        out.append(f'<text x="{label_w - 10}" y="{y + row_h / 2 + 4}" text-anchor="end" class="lab">{esc(lab)}</text>')
        out.append(f'<g><title>{esc(lab)}: {cnt:,} of {total:,} ({pct:.1f}%)</title>'
                   f'<rect x="{label_w}" y="{y}" width="{plot_w + 110}" height="{row_h}" fill="transparent"/>'
                   f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{row_h}" rx="3" fill="{BAR}"/></g>')
        out.append(f'<text x="{label_w + w + 8:.1f}" y="{y + row_h / 2 + 4}" class="val">'
                   f'{cnt:,} ({pct:.1f}%)</text>')
    out.append("</svg>")
    return "".join(out)


def histogram(values, log=False, bins=30, marker=None):
    """Vertical histogram with 2px gaps between bars; optional dashed median marker."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if log:
        v = v[v > 0]
    if len(v) == 0:
        return '<p class="muted">No values to plot.</p>'
    x = np.log10(v) if log else v
    lo, hi = float(x.min()), float(x.max())
    if hi == lo:
        lo, hi = lo - 0.5, hi + 0.5
    edges = np.linspace(lo, hi, bins + 1)
    cnt, _ = np.histogram(x, bins=edges)
    pw, ph = W - ML - MR, H - MT - MB
    ymax = max(cnt.max(), 1)
    sx = lambda t: ML + pw * (t - lo) / (hi - lo)
    sy = lambda c: MT + ph * (1 - c / ymax)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" class="chart">']
    step = next(s * 10 ** e for e in range(0, 12) for s in (1, 2, 5) if s * 10 ** e * 4 >= ymax)
    for t in range(0, int(ymax) + 1, int(step)):
        y = sy(t)
        out.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{ML - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{int(t):,}</text>')
    for i, c in enumerate(cnt):
        x0, x1 = sx(edges[i]) + 1, sx(edges[i + 1]) - 1
        a, b = edges[i], edges[i + 1]
        if log:
            a, b = 10 ** a, 10 ** b
        tip = f"{fmt(a)} to {fmt(b)}: {c:,} draws"
        y = sy(c)
        out.append(f'<g><title>{esc(tip)}</title>'
                   f'<rect x="{x0:.1f}" y="{MT}" width="{max(x1 - x0, 1):.1f}" height="{ph}" fill="transparent"/>')
        if c > 0:
            out.append(f'<rect x="{x0:.1f}" y="{y:.1f}" width="{max(x1 - x0, 1):.1f}" '
                       f'height="{MT + ph - y:.1f}" rx="2" fill="{BAR}"/>')
        out.append("</g>")
    out.append(f'<line x1="{ML}" x2="{W - MR}" y1="{MT + ph}" y2="{MT + ph}" class="axis"/>')
    if log:
        ticks = [t for t in range(math.floor(lo), math.ceil(hi) + 1) if lo - 1e-9 <= t <= hi + 1e-9]
        labels = [f"10^({t})" for t in ticks]
    else:
        ticks = [t for t in nice_ticks(lo, hi, 6) if lo - 1e-9 <= t <= hi + 1e-9]
        labels = [fmt(t) for t in ticks]
    for t, lab in zip(ticks, labels):
        out.append(f'<text x="{sx(t):.1f}" y="{MT + ph + 18}" text-anchor="middle" class="tick">{esc(lab)}</text>')
    if marker is not None:
        mv = math.log10(marker) if log and marker > 0 else marker
        if lo <= mv <= hi:
            mx = sx(mv)
            out.append(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="{MT}" y2="{MT + ph}" class="median"/>')
            anchor = "start" if mx < W - 140 else "end"
            dx = 6 if anchor == "start" else -6
            out.append(f'<text x="{mx + dx:.1f}" y="{MT - 8}" text-anchor="{anchor}" class="tick">'
                       f'median {esc(fmt(marker))}</text>')
    out.append("</svg>")
    return "".join(out)


def stats_table(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return ""
    q = np.percentile(v, [10, 50, 90])
    cells = [("draws", f"{len(v):,}"), ("mean", fmt(v.mean())), ("median", fmt(q[1])),
             ("10th pct", fmt(q[0])), ("90th pct", fmt(q[2])), ("min", fmt(v.min())), ("max", fmt(v.max()))]
    return ('<table class="stats"><tr>' + "".join(f"<th>{k}</th>" for k, _ in cells) + "</tr><tr>"
            + "".join(f"<td>{v}</td>" for _, v in cells) + "</tr></table>")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def as_bool(s):
    return s.map(lambda t: {"True": True, "False": False, True: True, False: False}.get(t, np.nan))


def column_section(name, meta, df):
    kind = meta["kind"]
    s = df[name] if name in df else pd.Series(dtype=object)
    body = []
    if kind in ("category", "bool"):
        s2 = as_bool(s) if kind == "bool" else s
        s2 = s2.dropna()
        s2 = s2[s2.astype(str) != ""]
        if len(s2) == 0:
            body.append('<p class="muted">Not filled in for any draw in this run.</p>')
        else:
            if name == "outcome":
                labels = [o for o in OUTCOMES]
            elif kind == "bool":
                labels = [True, False]
            else:
                labels = sorted(s2.unique(), key=lambda t: (float(t) if str(t).replace(".", "").isdigit() else 0, str(t)))
            counts = [int((s2 == l).sum()) for l in labels]
            shown = [str(int(float(l))) if kind == "category" and str(l).replace(".", "").isdigit() else str(l)
                     for l in labels]
            body.append(bar_chart(shown, counts, len(s2)))
            body.append(f'<p class="muted">{len(s2):,} draws.</p>')
    elif kind == "numeric":
        v = pd.to_numeric(s, errors="coerce")
        v = v[np.isfinite(v)]
        if len(v) == 0:
            body.append('<p class="muted">Not filled in for any draw in this run.</p>')
        else:
            pos = v[v > 0]
            heavy = len(pos) > 0 and np.percentile(pos, 99) > 20 * np.median(pos)
            use_log = meta.get("log", False) or (heavy and (v >= 0).all())
            plot_v, clipped = v, 0
            if not use_log and len(v) >= 20:
                lo, hi = np.percentile(v, [1, 99])
                spread = np.percentile(v, 75) - np.percentile(v, 25)
                if spread > 0 and (v.max() - v.min()) > 20 * spread:
                    plot_v = v[(v >= lo) & (v <= hi)]
                    clipped = len(v) - len(plot_v)
            body.append(histogram(plot_v.values, log=use_log, marker=float(np.median(v))))
            if clipped:
                body.append(f'<p class="muted">The chart shows the 1st to 99th percentile; {clipped:,} extreme draws '
                            f'fall outside it and are not drawn, but are included in the statistics.</p>')
            body.append(stats_table(v.values))
            if use_log:
                zeros = int((v == 0).sum())
                extra = f" {zeros:,} draws with value 0 are not shown in the chart but are included in the statistics." if zeros else ""
                why = "" if meta.get("log") else " (chosen automatically because the values span several orders of magnitude)"
                body.append(f'<p class="muted">Horizontal axis is on a log scale{why}.{extra}</p>')
    elif kind == "vector":
        filled = s.dropna()
        filled = filled[filled.astype(str) != ""]
        body.append(f'<p class="muted">Stored per draw, not plotted. Filled in for {len(filled):,} draws.</p>')
    elif kind == "text":
        filled = s.dropna()
        filled = filled[filled.astype(str) != ""]
        if len(filled) == 0:
            body.append('<p class="muted">Empty for every draw in this run.</p>')
        else:
            vc = filled.value_counts()
            body.append("<ul>" + "".join(f"<li>{esc(k)}: {v:,}</li>" for k, v in vc.items()) + "</ul>")
    head = " headline" if meta.get("headline") else ""
    return (f'<section class="col{head}" id="{esc(name)}"><h3><code>{esc(name)}</code></h3>'
            f'<p>{esc(meta["text"])}</p><p class="applies">Applies to: {esc(meta["applies"])}</p>'
            + "".join(body) + "</section>")


def tiles(df, settings):
    both = df[df.outcome.isin(["ip_unique", "ip_multiple"])]
    d = pd.to_numeric(both.dist_inf, errors="coerce")
    rf = as_bool(both.round_optimal)
    items = [
        ("total draws", f"{len(df):,}"),
        ("both optimal", f"{len(both):,} ({100 * len(both) / max(len(df), 1):.1f}%)"),
        ("median distance (inf-norm)", fmt(d.median()) if len(d) else "-"),
        ("max distance (inf-norm)", fmt(d.max()) if len(d) else "-"),
        ("rounding x* is IP optimal", f"{100 * rf.mean():.1f}%" if len(rf.dropna()) else "-"),
    ]
    bh = as_bool(both["bound_holds"]).dropna() if "bound_holds" in both else pd.Series(dtype=float)
    if len(bh):
        r = pd.to_numeric(both.dist_over_n_delta, errors="coerce")
        items.append(("draws violating dist <= n*Delta", f"{int((~bh.astype(bool)).sum()):,} of {len(bh):,}"))
        items.append(("largest dist / (n*Delta)", fmt(r.max())))
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="tv">{v}</div><div class="tl">{esc(k)}</div></div>' for k, v in items) + "</div>"


def settings_block(settings):
    keep = ["n", "m", "k_A", "k_b", "k_c", "A_integer", "b_integer", "c_integer", "seed",
            "target_both_optimal", "max_draws", "total_draws", "both_optimal", "hit_cap", "run_seconds",
            "solver_tol", "opt_tol", "dual_tol", "unique_tol", "tight_tol", "int_tol", "highs_version"]
    rows = "".join(f"<tr><th>{esc(k)}</th><td>{esc(fmt(settings[k]) if isinstance(settings[k], float) else settings[k])}</td></tr>"
                   for k in keep if k in settings)
    return f'<table class="settings">{rows}</table>'


CSS = """
.viz-root { color-scheme: light; --surface-1:#ffffff; --surface-2:#f6f6f4; --text-primary:#191919;
  --text-secondary:#666666; --grid:#e4e4e4; --series-1:#257de0; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root {
  color-scheme: dark; --surface-1:#191919; --surface-2:#222222; --text-primary:#efefef;
  --text-secondary:#9c9c9c; --grid:#333333; --series-1:#338ced; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; --surface-1:#191919; --surface-2:#222222;
  --text-primary:#efefef; --text-secondary:#9c9c9c; --grid:#333333; --series-1:#338ced; }
body { margin:0; }
.viz-root { background:var(--surface-1); color:var(--text-primary); min-height:100vh;
  font:15px/1.5 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width:760px; margin:0 auto; padding:32px 20px 64px; }
h1 { font-size:24px; margin:0 0 4px; } h2 { font-size:19px; margin:40px 0 8px; }
h3 { font-size:16px; margin:0 0 6px; } code { font-size:14px; }
p { margin:6px 0; } .muted, .applies { color:var(--text-secondary); font-size:13px; }
section.col { background:var(--surface-2); border-radius:8px; padding:16px 18px; margin:16px 0; }
section.headline { outline:2px solid var(--series-1); }
.chart { display:block; margin:10px 0 4px; overflow:visible; }
.chart text { fill:var(--text-primary); font-size:12px; }
.chart .tick { fill:var(--text-secondary); font-size:11px; }
.chart .grid { stroke:var(--grid); stroke-width:1; }
.chart .axis { stroke:var(--text-secondary); stroke-width:1; }
.chart .median { stroke:var(--text-primary); stroke-width:1.5; stroke-dasharray:4 3; }
.chart g:hover rect[fill^="var"] { opacity:.8; }
table { border-collapse:collapse; font-size:13px; }
.stats th, .stats td { padding:3px 10px 3px 0; text-align:left; }
.stats th { color:var(--text-secondary); font-weight:500; }
.settings th { text-align:left; color:var(--text-secondary); font-weight:500; padding:2px 16px 2px 0; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(130px, 1fr)); gap:10px; margin:16px 0; }
.tile { background:var(--surface-2); border-radius:8px; padding:12px; }
.tv { font-size:20px; font-weight:600; } .tl { color:var(--text-secondary); font-size:12px; }
nav { display:flex; flex-wrap:wrap; gap:4px 12px; } nav a { color:var(--series-1); font-size:13px; }
"""


def build(run_dir):
    df = pd.read_csv(os.path.join(run_dir, "output.csv"), dtype=str, keep_default_na=False)
    df = df.replace({"": np.nan, "nan": np.nan, "NaN": np.nan})
    sp = os.path.join(run_dir, "settings.json")
    settings = json.load(open(sp)) if os.path.exists(sp) else {}

    note = ""
    if settings.get("hit_cap"):
        note = (f'<p><strong>The run hit the cap of {settings["max_draws"]:,} draws before reaching '
                f'{settings["target_both_optimal"]:,} draws with both problems optimal.</strong></p>')

    shown = [c for c, m in COLUMNS.items() if m["kind"] not in ("setting", "id")]
    first = ["outcome", "dist_inf"]
    if "bound_holds" in df and df["bound_holds"].notna().any():
        first += ["bound_holds", "dist_over_n_delta", "delta"]
    order = first + [c for c in shown if c not in first]
    sections = "".join(column_section(c, COLUMNS[c], df) for c in order)
    nav = "".join(f'<a href="#{c}">{c}</a>' for c in order)

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LP vs IP proximity: {esc(os.path.basename(run_dir.rstrip('/')))}</title><style>{CSS}</style></head>
<body><div class="viz-root"><main>
<h1>LP vs IP proximity simulation</h1>
<p class="muted">{esc(run_dir)}. Each draw is a random (A, b, c); the LP is maximize c^T x subject to Ax &lt;= b with x free,
and the IP is the same with x integer. Hover over a bar for its exact count.</p>
{note}
{tiles(df, settings)}
<h2>Settings</h2>
{settings_block(settings)}
<h2>Columns</h2>
<p class="muted">One section per column of output.csv. The highlighted section is the main measurement.</p>
<nav>{nav}</nav>
{sections}
</main></div></body></html>"""
    path = os.path.join(run_dir, "report.html")
    with open(path, "w") as f:
        f.write(page)
    return path


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run = sys.argv[1]
    else:
        runs = sorted(glob.glob(os.path.join("results", "run_*")))
        if not runs:
            sys.exit("No run folders in results/. Run simulate.py first.")
        run = runs[-1]
    print("wrote", build(run))
