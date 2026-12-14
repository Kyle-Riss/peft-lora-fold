"""One figure, three panels, one per thing Reviewer 4 asked for.

  (a) the margin between the two fold rules at every tolerance from 1e-3 to 1e-9
  (b) the defective rule's error under every input family, against the tolerance
  (c) the gate's verdict on the bundle that shipped

Nothing else is in it. The mechanism drawing and the measured distributions live in the
other two figures; this one answers the comment and stops.
"""
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT_DIR = WORK
DATA = OUT_DIR / "xarm6_gate_sensitivity.json"
REAL = OUT_DIR / "xarm6_real_activations.json"
TOL = 1e-5

DERIVED = "#2a78d6"
ORDINARY = "#eb6834"
ACCEPT_FILL = "#dbe8f9"
REFUSE_FILL = "#fbdfd2"
INK, INK2, MUTED, SURFACE, BAND = "#0b0b0b", "#52514e", "#8a8882", "#fcfcfb", "#e8e8e4"
GLYPH = "DejaVu Sans"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif"],
    "mathtext.fontset": "stix", "font.size": 8.0,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 7.3, "ytick.labelsize": 7.3,
    "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": SURFACE, "pdf.fonttype": 42, "ps.fonttype": 42,
})

PRETTY = {"real": "REAL ACTIVATIONS", "normal": "standard normal", "uniform": "uniform",
          "heavy_tail": "Cauchy", "sparse_1pct": "sparse (1% nonzero)",
          "one_head": "one head only", "big_scale": r"normal $\times 10^{4}$",
          "small_scale": r"normal $\times 10^{-4}$"}


# ─────────────────────────────────────────── (a) margin across tolerances

def panel_margin(ax, sweep):
    der, ordi = sweep["worst_derived"], sweep["best_case_ordinary"]
    ax.set_xscale("log")
    ax.set_xlim(2e-10, 6e0)
    ax.set_ylim(-1.05, 1.95)
    ax.set_yticks([])
    ax.set_xlabel("relative error  /  gate tolerance")
    ax.text(-0.012, 1.0, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="bottom", ha="right")
    ax.set_title("margin between the two fold rules, 1e-3 down to 1e-9",
                 fontsize=8.4, color=INK, pad=6)

    ax.axvspan(der, ordi, color=BAND, zorder=0)
    ax.axvspan(2e-10, der, facecolor="#f4f3f0", edgecolor="#dedcd6", zorder=0,
               hatch="////", lw=0.0)

    ax.annotate("", xy=(der, 1.20), xytext=(ordi, 1.20),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text((der * ordi) ** 0.5, 1.33,
            f"separation  {ordi / der:.1e}".replace("e+05", r"$\times10^{5}$"),
            ha="center", va="bottom", fontsize=7.8, color=INK)
    ax.text((der * ordi) ** 0.5, 1.05,
            "every tolerance in this band gives the same verdict",
            ha="center", va="top", fontsize=7.3, color=INK2)

    for val, color, name, sub, ha in ((der, DERIVED, "derived (correct)",
                                       "float32 round-off", "left"),
                                      (ordi, ORDINARY, "ordinary (defect)",
                                       "the defect", "right")):
        ax.vlines(val, 0.04, 0.94, color=color, lw=1.8, zorder=3)
        ax.plot([val], [0.94], marker="o", ms=5, color=color, mec=SURFACE, mew=1.0, zorder=4)
        dx = 1.55 if ha == "left" else 1 / 1.55
        ax.text(val * dx, 0.62, f"{name}\n{val:.2e}", ha=ha, va="center", fontsize=7.5,
                color=color, fontweight="bold", linespacing=1.35)
        ax.text(val * dx, 0.22, sub, ha=ha, va="center", fontsize=7.1, color=INK2)

    for row in sweep["table"]:
        ok = row["derived_passes"]
        ax.plot([row["tol"]], [-0.44], marker="o" if ok else "x", ms=4.6,
                color=DERIVED if ok else ORDINARY, zorder=4, mew=1.3,
                mec=SURFACE if ok else ORDINARY, mfc=DERIVED if ok else "none")
    ax.text(1.1e-8, -0.80, "correct conversion refused", fontsize=7.1, color=ORDINARY,
            ha="center", va="center")
    ax.text(1.0e-4, -0.80, "correct conversion accepted", fontsize=7.1, color=DERIVED,
            ha="center", va="center")
    ax.text(1.1e-8, 1.12, "tolerance below the\nfloat32 round-off floor", fontsize=7.1,
            color=INK2, ha="center", va="center", linespacing=1.35)


# ────────────────────────────────── (b) the defect under every input

def panel_inputs(ax_gap, ax_zoom, probes, tail, real):
    """Two axes, one row set: the gap on a log axis, the spread on a linear one.

    An earlier version drew only the spread, with the ratio to the tolerance printed in a
    column. That printed a claim the picture did not support -- the tolerance was five
    decades off-scale, so the distance the sentence asserted was nowhere on the page. The
    left axis fixes that: the tolerance is drawn, and the empty span between it and the
    nearest measurement IS the factor. The right axis keeps the within-row detail the log
    scale destroys.
    """
    rows = []
    if real:
        rows.append(("real", real["ordinary_min"], real["ordinary_med"],
                     real["ordinary_max"]))
    for k, v in probes.items():
        rows.append((k, v["ordinary_min"], v["ordinary_med"], v["ordinary_max"]))
    rows.append((f"{tail['n']:,} normal draws", tail["min"], tail["median"], tail["max"]))

    gmin = min(r[1] for r in rows)
    hi = max(r[3] for r in rows)
    algebraic = 0.875

    for ax in (ax_gap, ax_zoom):
        ax.set_ylim(-0.95, len(rows) - 0.25)
        ax.set_yticks(range(len(rows)))
        ax.invert_yaxis()
    ax_gap.set_yticklabels([PRETTY.get(r[0], r[0]) for r in rows], fontsize=7.3)
    ax_zoom.set_yticklabels([])
    for lab, r in zip(ax_gap.get_yticklabels(), rows):
        if r[0] == "real":
            lab.set_fontweight("bold"); lab.set_color(INK)

    # ── left: the gap, on a log axis that holds both the tolerance and the data
    ax_gap.set_xscale("log")
    ax_gap.set_xlim(3e-6, 4.0)
    ax_gap.set_xlabel("relative error of the ordinary fold")
    ax_gap.text(-0.012, 1.0, "b", transform=ax_gap.transAxes, fontsize=11,
                fontweight="bold", va="bottom", ha="right")
    ax_gap.axvspan(1e-5, gmin, color="#f4f3f0", zorder=0)
    ax_gap.axvline(TOL, color=INK, lw=1.2, zorder=3)
    ax_gap.text(TOL * 1.35, len(rows) - 0.55, "gate tolerance\n$10^{-5}$", fontsize=7.2,
                color=INK, ha="left", va="center", linespacing=1.3)

    mid = len(rows) / 2 - 1.15
    ax_gap.annotate("", xy=(TOL, mid), xytext=(gmin, mid),
                    arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9,
                                    shrinkA=0, shrinkB=0))
    ax_gap.text((TOL * gmin) ** 0.5, mid - 0.22,
                f"$\\times\\,{gmin / TOL / 1e4:.1f}\\times 10^{{4}}$",
                ha="center", va="bottom", fontsize=8.2, color=INK, fontweight="bold")
    ax_gap.text((TOL * gmin) ** 0.5, mid + 0.30,
                "nothing measured ever lands in here",
                ha="center", va="top", fontsize=7.1, color=INK2)

    for j, (_k, mn, md, mx) in enumerate(rows):
        ax_gap.plot([mn, mx], [j, j], color=ORDINARY, lw=3.0, solid_capstyle="butt",
                    zorder=4)
    # The point of this axis is not only the distance but the alignment: nine different
    # probe conditions land in one narrow column, which is what "insensitive to the input"
    # looks like. Bracket it so the reader does not have to be told.
    hi_all = max(r[3] for r in rows)
    ax_gap.annotate("", xy=(gmin * 0.88, -0.40), xytext=(hi_all * 1.14, -0.40),
                    arrowprops=dict(arrowstyle="|-|,widthA=0.3,widthB=0.3",
                                    color=ORDINARY, lw=0.9, shrinkA=0, shrinkB=0))
    ax_gap.text((gmin * hi_all) ** 0.5, -0.48, "all nine inputs land here",
                ha="center", va="bottom", fontsize=7.1, color=ORDINARY)
    ax_gap.set_title("the tolerance and the measurements on one axis",
                     fontsize=8.0, color=INK, pad=6)

    # ── right: the spread the log axis cannot show
    pad = (hi - min(gmin, algebraic)) * 0.08
    ax_zoom.set_xlim(min(gmin, algebraic) - pad, hi + pad)
    ax_zoom.set_xlabel("same data, linear detail")
    ax_zoom.axvline(algebraic, color=MUTED, lw=1.0, ls=(0, (4, 2.5)), zorder=1)
    ax_zoom.text(algebraic, -0.70, r"$1-1/N=0.875$", fontsize=7.0, color=INK2,
                 ha="center", va="bottom")
    for j, (_k, mn, md, mx) in enumerate(rows):
        ax_zoom.plot([mn, mx], [j, j], color=ORDINARY, lw=2.4, solid_capstyle="round",
                     zorder=3, alpha=0.9)
        ax_zoom.plot([md], [j], marker="o", ms=5.2, color=ORDINARY, mec=SURFACE,
                     mew=1.1, zorder=4)
    ax_zoom.set_title("min \u2013 median \u2013 max", fontsize=8.0, color=INK, pad=6)


# ───────────────────────────────── (c) the bundle that shipped

def panel_blocked(ax, gate, ident):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1.55)
    ax.axis("off")
    ax.text(0.0, 1.50, "c", fontsize=11, fontweight="bold", va="top")
    ax.text(5.0, 1.50, "the bundle that shipped, run through the gate",
            fontsize=8.4, color=INK, ha="center", va="top")

    def rbox(x, y, w, h, text, edge, face="none", size=7.3, weight="normal", color=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.015,rounding_size=0.06",
                                    facecolor=face, edgecolor=edge, linewidth=0.8, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                zorder=3, fontweight=weight, color=color, linespacing=1.4)

    def arrow(x0, x1, y):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                     mutation_scale=8, linewidth=0.9, color=MUTED, zorder=2))

    y = 0.72
    rbox(0.0, y, 2.15, 0.52, "E7 grounded v1\n18 layers, real adapters", MUTED)
    arrow(2.2, 2.75, y + 0.26)
    rbox(2.8, y, 2.2, 0.52, "fold with $W+AB$\n(the rule that shipped)", ORDINARY)
    arrow(5.05, 5.55, y + 0.26)
    rbox(5.6, y, 0.95, 0.52, "gate", INK2, size=7.6, weight="bold")
    arrow(6.6, 7.1, y + 0.26)

    ax.add_patch(FancyBboxPatch((7.15, y - 0.04), 2.85, 0.60,
                                boxstyle="round,pad=0.015,rounding_size=0.06",
                                facecolor=REFUSE_FILL, edgecolor=ORDINARY,
                                linewidth=0.9, zorder=2))
    ax.text(7.52, y + 0.37, "✗", ha="center", va="center", fontsize=10,
            family=GLYPH, color=ORDINARY, zorder=3)
    ax.text(7.72, y + 0.37, "BLOCKED", ha="left", va="center", fontsize=8.0,
            fontweight="bold", color=ORDINARY, zorder=3)
    ax.text(8.57, y + 0.12,
            f"rel {gate['ordinary']['rel_error']:.2e}  (tol {TOL:.0e})",
            ha="center", va="center", fontsize=7.1, color=INK2, zorder=3)

    m = ident["median"]
    ax.text(0.0, 0.44,
            "That branch is the one the shipped bundle came from: its merged "
            f"$o_\\mathrm{{proj}}$ matches the ordinary fold to {m['shipped_vs_ordinary']:.3f} "
            f"and the derived fold only to {m['shipped_vs_derived']:.3f}.",
            fontsize=7.4, color=INK, va="top", ha="left")
    ax.text(0.0, 0.17, "CONVERSION ABORTED -- operator attn_vec_einsum_1, orphan ['N'], "
            "18 layers.  The bundle is never written.",
            fontsize=7.4, color=ORDINARY, va="top", ha="left", fontweight="bold")


def main():
    d = json.loads(DATA.read_text())
    real = json.loads(REAL.read_text()) if REAL.exists() else None

    # Two variants. (c) is a flow diagram carrying one number, so a paper that quotes the
    # abort line and the 0.103/0.898 identification in the text loses nothing by dropping
    # it; a paper that does not must keep it.
    for stem, with_c in (("fig_comment4", True), ("fig_comment4_ab", False)):
        if with_c:
            fig = plt.figure(figsize=(7.16, 7.6))
            gs = fig.add_gridspec(3, 2, height_ratios=[1.00, 1.22, 0.58],
                                  width_ratios=[1.25, 1.0], hspace=0.56, wspace=0.07,
                                  left=0.175, right=0.975, top=0.955, bottom=0.055)
        else:
            fig = plt.figure(figsize=(7.16, 6.1))
            gs = fig.add_gridspec(2, 2, height_ratios=[1.00, 1.22],
                                  width_ratios=[1.25, 1.0], hspace=0.50, wspace=0.07,
                                  left=0.175, right=0.975, top=0.945, bottom=0.070)
        panel_margin(fig.add_subplot(gs[0, :]), d["sweep"])
        panel_inputs(fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]),
                     d["random_probes"], d["left_tail"], real)
        if with_c:
            panel_blocked(fig.add_subplot(gs[2, :]), d["real_gate"], d["identify"])

        for ext in ("png", "pdf"):
            out = OUT_DIR / f"{stem}.{ext}"
            fig.savefig(out, dpi=220 if ext == "png" else None, bbox_inches="tight")
            print(f"→ {out}")
        plt.close(fig)


if __name__ == "__main__":
    main()
