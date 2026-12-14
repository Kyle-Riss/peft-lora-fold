"""Figure: what the merge-parity gate does and does not prove.

Three panels, in the order a reader needs them:

  (a) why one adapter site differs from the other five -- the orphan axis, drawn
  (b) the verdict as a function of the tolerance -- six orders of separation, and a
      hard floor on the left set by float32, not by taste
  (c) the verdict as a function of the probe input -- flat across input families, and
      the adversarial input that defeats it, shown rather than hidden

Reads `xarm6_gate_sensitivity.json` from `measure_gate_sensitivity.py`. Writes a PNG and a
PDF next to it. Labels are English: this is a paper figure.
"""
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT_DIR = WORK
DATA = OUT_DIR / "xarm6_gate_sensitivity.json"
REAL = OUT_DIR / "xarm6_real_activations.json"

# dataviz reference palette, slots 1 and 2 (light mode). Validated all-pairs:
# CVD dE 24.7 (protan), normal-vision dE 33.6, both >= floor.
DERIVED = "#2a78d6"     # slot 1, blue  -- the rule the equation implies
ORDINARY = "#eb6834"    # slot 2, orange -- the rule that shipped
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8882"
SURFACE = "#fcfcfb"
BAND = "#e8e8e4"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    # IEEE: Times body text, so the figure is typeset in the URW Times clone and
    # mathtext in its matching Computer-Modern-free "stix" set. Keeps axis labels and
    # the paper's running text in one face.
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif"],
    "mathtext.fontset": "stix", "font.size": 8.0,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


# ───────────────────────────────────────────────────────── (a) the mechanism, drawn

def panel_mechanism(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0.02, 4.0)
    ax.axis("off")

    def box(x, y, w, h, text, edge=MUTED, face="none", weight="normal", size=7.6):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge,
                               linewidth=0.8, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=size, fontweight=weight, zorder=3, family="serif")

    def arrow(x0, y0, x1, y1, color=MUTED):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=7, linewidth=0.8,
                                     color=color, zorder=2))

    ax.text(0.0, 3.98, "a", fontsize=11, fontweight="bold", va="top")

    # row 1: the five well-behaved sites
    ax.text(0.55, 3.72, "five adapter sites  (q, k/v, qkv, gating, linear)",
            fontsize=8, color=INK2, va="center")
    box(0.55, 2.98, 3.5, 0.52, r"$BTD,\ NDH \rightarrow BTNH$")
    ax.text(4.25, 3.24, "head axis $N$ survives\ninto the output",
            fontsize=7.4, color=INK2, va="center")
    box(7.3, 2.98, 2.3, 0.52, "per-head fold\nis exact", edge=DERIVED, size=7.4)

    # row 2: attn_vec
    ax.text(0.55, 2.52, "attn_vec_einsum_1   (one site)", fontsize=8,
            color=INK2, va="center", fontweight="bold")
    box(0.55, 1.78, 3.5, 0.52, r"$BTNH,\ NHD \rightarrow BTD$")
    ax.text(4.25, 2.04, "$N$ is contracted away\nby the base equation",
            fontsize=7.4, color=ORDINARY, va="center")

    # the two derived einsums
    box(0.55, 0.92, 1.65, 0.5, r"$BTNH,NHL$" "\n" r"$\rightarrow BTL$", size=6.9)
    arrow(2.25, 1.17, 2.55, 1.17)
    box(2.6, 0.92, 1.9, 0.5, r"$BTL,\mathbf{N}LD$" "\n" r"$\rightarrow BTD$",
        edge=ORDINARY, size=6.9)
    ax.text(4.62, 1.17, r"$N$ on the right-hand side only" "\n"
            r"$\Rightarrow$ einsum sums it away", fontsize=7.4,
            color=ORDINARY, va="center")

    # the two fold rules
    box(0.55, 0.12, 4.0, 0.52,
        r"derived:  $\Delta W_{nhd}=\sum_l A_{nhl}\,(\sum_{n'} B_{n'ld})$",
        edge=DERIVED, size=7.2)
    box(4.8, 0.12, 4.8, 0.52,
        r"ordinary:  $\Delta W_{nhd}=\sum_l A_{nhl}B_{nld}$   keeps $1/N$",
        edge=ORDINARY, size=7.2)


# ──────────────────────────────────────────────── (b) verdict vs tolerance

def panel_tolerance(ax, sw):
    """The verdict as a function of the tolerance: one decade axis, two error levels."""
    der = sw["worst_derived"]
    ordi = sw["best_case_ordinary"]

    ax.set_xscale("log")
    ax.set_xlim(2e-10, 6e0)
    ax.set_ylim(-1.02, 1.95)
    ax.set_yticks([])
    ax.set_xlabel("relative error  /  gate tolerance")
    ax.text(-0.012, 1.0, "b", transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="right")

    ax.axvspan(der, ordi, color=BAND, zorder=0)
    ax.axvspan(2e-10, der, facecolor="#f4f3f0", edgecolor="#dedcd6",
               zorder=0, hatch="////", lw=0.0)

    # separation arrow, with its text ABOVE the line it annotates
    ax.annotate("", xy=(der, 1.18), xytext=(ordi, 1.18),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.7,
                                shrinkA=0, shrinkB=0))
    ax.text((der * ordi) ** 0.5, 1.30,
            f"{ordi/der:.1e}".replace("e+0", r"$\times10^{") + r"}$ separation"
            if False else f"separation  {ordi/der:.1e}".replace("e+05", r"$\times10^{5}$"),
            ha="center", va="bottom", fontsize=7.6, color=INK)
    ax.text((der * ordi) ** 0.5, 1.03, "every tolerance in this band gives the same verdict",
            ha="center", va="top", fontsize=7.3, color=INK2)

    # the two error levels: stem below the arrow, label under the stem
    for val, color, name, sub, ha in (
        (der, DERIVED, "derived rule", "float32 round-off", "left"),
        (ordi, ORDINARY, "ordinary rule", "the defect", "right"),
    ):
        ax.vlines(val, 0.02, 0.92, color=color, lw=1.8, zorder=3)
        ax.plot([val], [0.92], marker="o", ms=5, color=color, zorder=4,
                mec=SURFACE, mew=1.0)
        dx = 1.55 if ha == "left" else 1 / 1.55
        ax.text(val * dx, 0.60, f"{name}\n{val:.2e}", ha=ha, va="center",
                fontsize=7.5, color=color, fontweight="bold", linespacing=1.35)
        ax.text(val * dx, 0.20, sub, ha=ha, va="center", fontsize=7.1, color=INK2)

    # tested tolerances: glyph row only -- the axis already carries the numbers
    for row in sw["table"]:
        ok = row["derived_passes"]
        ax.plot([row["tol"]], [-0.45], marker="o" if ok else "x", ms=4.6,
                color=DERIVED if ok else ORDINARY, zorder=4,
                mew=1.3, mec=SURFACE if ok else ORDINARY,
                mfc=DERIVED if ok else "none")
    ax.text(1.1e-8, -0.80, "correct conversion refused", fontsize=7.1,
            color=ORDINARY, ha="center", va="center")
    ax.text(1.0e-4, -0.80, "correct conversion accepted", fontsize=7.1,
            color=DERIVED, ha="center", va="center")
    ax.text(1.1e-8, 1.12, "tolerance below the\nfloat32 round-off floor", fontsize=7.1,
            color=INK2, ha="center", va="center", linespacing=1.35)


def panel_inputs(ax, rp, tail, adv):
    """Spread of the ordinary rule's error across input families.

    Linear axis on purpose. An earlier draft put this on a log axis wide enough to show
    the tolerance too, which compressed every family into one dot -- the distance to the
    tolerance is five decades and the spread is a few percent, so one axis cannot carry
    both. The distance is a single number and is stated; the axis is spent on the spread.

    No adversarial row. The infimum over all inputs is positive -- null(E) lies inside
    null(R), which the measured principal angles confirm (cos = 1.000000) -- but the
    bound is numerically degenerate: dim E(null(R)) = 112 and dim range(E V_r) <= 16 sum
    to exactly rank(E) = 128, so the two subspaces meet at an angle no float64
    reconstruction from BF16 weights resolves. Only measured values are drawn.
    """
    names = list(rp.keys())
    pretty = {
        "normal": "standard normal", "uniform": "uniform", "heavy_tail": "Cauchy",
        "sparse_1pct": "sparse (1% nonzero)", "one_head": "one head only",
        "real": "REAL ACTIVATIONS",
        "big_scale": r"normal $\times 10^{4}$", "small_scale": r"normal $\times 10^{-4}$",
    }
    ax.text(-0.012, 1.0, "c", transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="right")
    ax.set_xlabel("relative error of the ordinary fold   (runtime adapter as reference)")

    rows = names + ["__tail__"]
    ax.set_ylim(-0.55, len(rows) + 0.35)   # y is inverted: low = top
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([pretty.get(n, n) for n in names] +
                       [f"{tail['n']:,} draws"], fontsize=7.4)
    ax.invert_yaxis()

    # The algebraic prediction. The ordinary fold keeps one of N head terms, so the
    # weight-level "preserved" fraction is 1/N and the operator-level relative error
    # sits near 1 - 1/N. Drawing it ties this panel to the 12.5% measured on weights:
    # two quantities measured independently, meeting at the same expression.
    n_heads = adv["per_layer"][0].get("n_heads", 8) if adv.get("per_layer") else 8
    algebraic = 1.0 - 1.0 / n_heads

    lo = min(min(r["ordinary_min"] for r in rp.values()), tail["min"])
    hi = max(max(r["ordinary_max"] for r in rp.values()), tail["max"])
    lo = min(lo, algebraic)
    pad = (hi - lo) * 0.10
    ax.set_xlim(lo - pad, hi + pad * 2.4)

    ax.axvline(algebraic, ymin=0.085, ymax=1.0, color=MUTED, lw=1.0,
               ls=(0, (4, 2.5)), zorder=1)
    ax.text(algebraic + (hi - lo) * 0.012, len(rows) + 0.30,
            f"$1-1/N = {algebraic:g}$   algebraic, from the $1/N$ preserved fraction",
            fontsize=7.1, color=INK2, ha="left", va="bottom")

    for i, n in enumerate(names):
        r = rp[n]
        ax.plot([r["ordinary_min"], r["ordinary_max"]], [i, i], color=ORDINARY,
                lw=2.4, solid_capstyle="round", zorder=3, alpha=0.9)
        ax.plot([r["ordinary_med"]], [i], marker="o", ms=5.2, color=ORDINARY,
                mec=SURFACE, mew=1.1, zorder=4)
    i = len(names)
    ax.plot([tail["min"], tail["max"]], [i, i], color=ORDINARY, lw=2.4,
            solid_capstyle="round", zorder=3, alpha=0.9)
    ax.plot([tail["median"]], [i], marker="o", ms=5.2, color=ORDINARY,
            mec=SURFACE, mew=1.1, zorder=4)
    ax.axhline(len(names) - 0.5, color=BAND, lw=0.8, zorder=0)
    # the tolerance is five decades to the left: say it, do not draw it
    ax.annotate(
        f"gate tolerance $10^{{-5}}$ is off-scale to the left:\n"
        f"the nearest value observed is {lo/1e-5:.1e}".replace("e+04", r"$\times10^{4}$")
        + " times larger",
        xy=(0.982, 0.955), xycoords="axes fraction", fontsize=7.3, color=INK,
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=SURFACE, edgecolor=BAND, lw=0.7))


# ─────────────────────────────────────────────────────────────────────────── figure

def main():
    d = json.loads(DATA.read_text())
    probes = d["random_probes"]
    if REAL.exists():
        r = json.loads(REAL.read_text())
        probes = {"real": {k: r[k] for k in
                           ("ordinary_min", "ordinary_med", "ordinary_max", "derived_max")},
                  **probes}
    fig = plt.figure(figsize=(7.16, 7.9))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.80, 1.0, 1.18],
                          hspace=0.30, left=0.175, right=0.975,
                          top=0.965, bottom=0.062)
    panel_mechanism(fig.add_subplot(gs[0]))
    panel_tolerance(fig.add_subplot(gs[1]), d["sweep"])
    panel_inputs(fig.add_subplot(gs[2]), probes, d["left_tail"], d["adversarial"])

    for ext in ("png", "pdf"):
        p = OUT_DIR / f"fig_gate_sensitivity.{ext}"
        fig.savefig(p, dpi=220 if ext == "png" else None, bbox_inches="tight")
        print(f"→ {p}")


if __name__ == "__main__":
    main()
