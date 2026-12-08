"""Matplotlib rendering: reachability heatmaps, priority-coloured elements, move arrows, PDF report."""
from __future__ import annotations

import io
import textwrap

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from .reachability import EASY_THRESHOLD, MODERATE_THRESHOLD, ReachabilityZone  # noqa: E402

CAPTION = ("Blue shading = thumb reach (darker = easier; dashed lines at 70 / 40). "
           "Red-to-green boxes show lower-to-higher element priority. Arrows = recommended moves.")
CONTAINER_TYPES = {"list", "image", "text"}


def _draw_layout(ax, elements, zone: ReachabilityZone, title, screenshot=None, moves=None,
                 show_heatmap=True, show_scores=True):
    W, H = zone.device_width, zone.device_height
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10, fontweight="bold")
    if screenshot is not None:
        ax.imshow(np.asarray(screenshot.convert("RGB")), extent=(0, W, H, 0), zorder=0)
    else:
        ax.add_patch(Rectangle((0, 0), W, H, facecolor="#fafafa", edgecolor="#999", zorder=0))
    if show_heatmap:
        res = max(10, int(min(W, H) / 40))
        heat = zone.generate_heatmap(resolution=res)
        ax.imshow(heat, extent=(0, heat.shape[1] * res, heat.shape[0] * res, 0), cmap="Blues",
                  vmin=0, vmax=100, alpha=0.5, interpolation="bilinear", zorder=1, aspect="auto")
        ys, xs = (np.arange(heat.shape[0]) + .5) * res, (np.arange(heat.shape[1]) + .5) * res
        ax.contour(xs, ys, heat, levels=[MODERATE_THRESHOLD, EASY_THRESHOLD], colors=["#1f4e8c"],
                   linestyles="dashed", linewidths=0.8, zorder=2)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
    cmap = matplotlib.colormaps["RdYlGn"]
    fs = 5.5
    for e in elements:
        p = float(e.get("priority_score", 0.5))
        container = e.get("type") in CONTAINER_TYPES
        color = cmap(p)
        ax.add_patch(Rectangle((e["x"], e["y"]), e["width"], e["height"],
                               facecolor=color if not container else "none",
                               alpha=0.35 if not container else 1.0,
                               edgecolor=color if not container else "#777",
                               linestyle="-" if not container else ":", linewidth=1.2, zorder=3))
        if show_scores and not container and e["width"] > W * 0.07:
            txt = f"{e.get('label', '')}\n{p * 100:.0f}% | R{e.get('reachability_score', 0):.0f}"
        else:
            txt = e.get("label", "") if container or e["width"] > W * 0.07 else ""
        if txt:
            ax.text(e["x"] + e["width"] / 2, e["y"] + e["height"] / 2, txt, ha="center", va="center",
                    fontsize=fs, color="#111", zorder=5, clip_on=True)
    for m in moves or []:
        f, t, e = m["from"], m["to"], m
        if not t:
            continue
        w, h = e["_w"], e["_h"]
        ax.add_patch(Rectangle((f["x"], f["y"]), w, h, fill=False, edgecolor="#444", linestyle="--",
                               linewidth=0.9, zorder=4))
        ax.add_patch(FancyArrowPatch((f["x"] + w / 2, f["y"] + h / 2), (t["x"] + w / 2, t["y"] + h / 2),
                                     arrowstyle="->", mutation_scale=10, color="#222", linewidth=1.3,
                                     zorder=6, connectionstyle="arc3,rad=0.15"))


def _moves_with_size(recommendations, elements):
    sizes = {e["id"]: (e["width"], e["height"]) for e in elements}
    out = []
    for r in recommendations:
        if r["action"] in ("move", "swap") and r["element_id"] in sizes:
            w, h = sizes[r["element_id"]]
            out.append({**r, "_w": w, "_h": h})
    return out


def _fig_size(zone):
    ratio = zone.device_height / zone.device_width
    return 4.0, 4.0 * ratio + 0.5


def render_layout_png(elements, zone, title="Layout", screenshot=None, recommendations=None,
                      dpi=80) -> bytes:
    fw, fh = _fig_size(zone)
    fig = Figure(figsize=(fw, fh), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    _draw_layout(ax, elements, zone, title, screenshot,
                 moves=_moves_with_size(recommendations or [], elements))
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


def comparison_figure(scored, optimized, zone, recommendations, screenshot=None, title="",
                      priority_label="predicted frequency"):
    fw, fh = _fig_size(zone)
    fig = Figure(figsize=(fw * 2 + 0.4, fh + 0.6), dpi=80)
    FigureCanvasAgg(fig)
    a1, a2 = fig.subplots(1, 2)
    _draw_layout(a1, scored, zone, "Original layout", screenshot)
    _draw_layout(a2, optimized, zone, "Optimized layout", screenshot,
                 moves=_moves_with_size(recommendations, optimized))
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    caption = CAPTION + f" Priority scores indicate {priority_label}."
    fig.text(0.5, 0.01, "\n".join(textwrap.wrap(caption, 120)), ha="center", va="bottom", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return fig


def render_comparison_png(scored, optimized, zone, recommendations, screenshot=None, title="",
                          priority_label="predicted frequency") -> bytes:
    fig = comparison_figure(scored, optimized, zone, recommendations, screenshot, title, priority_label)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


def _text_page(lines, title, mono=True):
    fig = Figure(figsize=(8.5, 11), dpi=80)
    FigureCanvasAgg(fig)
    fig.text(0.06, 0.96, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.06, 0.92, "\n".join(lines), fontsize=7.2, va="top",
             family="monospace" if mono else None, linespacing=1.35)
    return fig


def build_pdf_report(result: dict, zone: ReachabilityZone, screenshot=None,
                     title="One-Handed Optimizer report", priority_label="predicted frequency") -> bytes:
    """Single PDF: before/after figure, summary, per-element table, recommendations."""
    scored, optimized = result["elements"], result["optimized_elements"]
    recs, s = result["recommendations"], result["summary"]
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(comparison_figure(scored, optimized, zone, recs, screenshot,
                                      title=f"{title}: {result.get('app', 'custom')}",
                                      priority_label=priority_label))
        lines = [
            f"Device {zone.device_width:.0f}x{zone.device_height:.0f}px, {zone.hand_side}-handed",
            f"Movable elements: {s['n_movable']}   moved: {s['n_moved']}   unresolved: {s['n_unresolved']}",
            f"Mean reachability (movable): {s['mean_reach_before']:.1f} -> {s['mean_reach_after']:.1f}",
            f"Priority group ({priority_label}, score>=0.5): {s['freq_mean_reach_before']:.1f} -> {s['freq_mean_reach_after']:.1f}",
            f"Priority group in easy zone (>=70): {s['freq_pct_easy_before']:.0f}% -> {s['freq_pct_easy_after']:.0f}%",
            "", "RECOMMENDATIONS", "-" * 100,
        ]
        if result.get("warnings"):
            lines += ["", "NOTES", "-" * 100]
            for warning in result["warnings"]:
                lines += textwrap.wrap("* " + warning, 110, subsequent_indent="  ")
        for r in recs:
            lines += textwrap.wrap("* " + r["suggestion"], 110, subsequent_indent="  ")
        if not recs:
            lines.append("No changes recommended.")
        lines += ["", "ELEMENTS", f"{'label':28s}{'type':8s}{'P(freq)':>9s}{'reach':>8s}{'-> after':>10s}  status",
                  "-" * 100]
        for b, a in zip(scored, optimized):
            lines.append(f"{str(b.get('label', ''))[:27]:28s}{str(b.get('type', ''))[:7]:8s}"
                         f"{b['priority_score'] * 100:8.0f}%{b['reachability_score']:8.0f}"
                         f"{a['reachability_score']:10.0f}  {b['status']}")
        pdf.savefig(_text_page(lines[:70], "Summary and recommendations"))
        if len(lines) > 70:
            pdf.savefig(_text_page(lines[70:140], "Summary (continued)"))
    return buf.getvalue()


def render_summary_chart(app_names, before, after, ylabel, title) -> bytes:
    """Grouped bar chart used in the evaluation report."""
    fig = Figure(figsize=(10, 4.2), dpi=90)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    x = np.arange(len(app_names))
    ax.bar(x - 0.2, before, 0.4, label="Original", color="#9ecae1")
    ax.bar(x + 0.2, after, 0.4, label="Optimized", color="#08519c")
    ax.set_xticks(x)
    ax.set_xticklabels(app_names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.set_ylim(0, 100)
    ax.axhline(EASY_THRESHOLD, color="#555", linestyle="--", linewidth=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()
