"""Reviewer-facing figure: can the gate's verdict be flipped, and did it catch the real one?

The companion figure plots the measured errors. A reviewer asking "is this sensitive to
your threshold and your activations?" is not asking for errors -- they are asking whether
any choice they could have made would have changed the ANSWER. So this figure plots the
answer itself, one cell per choice, and lets the eye count the cells that disagree.

  (a) why only one of six adapter sites is affected
  (b) the decision map: every tolerance x every input family x both fold rules. The only
      boundary anywhere is vertical, i.e. it moves with the tolerance and never with the
      input -- and it never appears at all for the defective rule.
  (c) the gate run on the real artifact: the checkpoint that produced the bundle that
      shipped, folded both ways, with the verdicts it actually printed.

Reads `xarm6_gate_sensitivity.json`.
"""
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT_DIR = WORK
DATA = OUT_DIR / "xarm6_gate_sensitivity.json"
REAL = OUT_DIR / "xarm6_real_activations.json"

DERIVED = "#2a78d6"
ORDINARY = "#eb6834"
ACCEPT_FILL = "#dbe8f9"
REFUSE_FILL = "#fbdfd2"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8882"
SURFACE = "#fcfcfb"
BAND = "#e8e8e4"
GLYPH = "DejaVu Sans"          # Nimbus Roman has no check/ballot-x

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

PRETTY = {
    "real": "REAL ACTIVATIONS",
    "normal": "standard normal", "uniform": "uniform", "heavy_tail": "Cauchy",
    "sparse_1pct": "sparse (1% nonzero)", "one_head": "one head only",
    "big_scale": r"normal $\times 10^{4}$", "small_scale": r"normal $\times 10^{-4}$",
}


# ───────────────────────────────────────────────────────────── (a) the mechanism

def panel_mechanism(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0.05, 3.1)
    ax.axis("off")

    def box(x, y, w, h, text, edge=MUTED, size=7.5, weight="normal"):
        ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=edge,
                               linewidth=0.8, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=size, fontweight=weight, zorder=3)

    ax.text(0.0, 3.02, "a", fontsize=11, fontweight="bold", va="top")

    ax.text(0.55, 2.86, "five of six adapter sites", fontsize=7.9, color=INK2, va="center")
    box(0.55, 2.18, 3.3, 0.50, r"$BTD,\ NDH \rightarrow BTNH$")
    ax.text(4.05, 2.43, r"head axis $N$ reaches the output", fontsize=7.4, color=INK2,
            va="center")
    box(7.55, 2.18, 2.05, 0.50, "ordinary fold\nis exact", edge=DERIVED, size=7.3)

    ax.text(0.55, 1.80, "attn_vec_einsum_1  (one site)", fontsize=7.9, color=INK,
            va="center", fontweight="bold")
    box(0.55, 1.12, 3.3, 0.50, r"$BTNH,\ NHD \rightarrow BTD$")
    ax.text(4.05, 1.37, r"$N$ is contracted away, so the adapter's $B$"
            "\n" r"is shared by every head", fontsize=7.4, color=ORDINARY, va="center",
            linespacing=1.4)
    box(7.55, 1.12, 2.05, 0.50, "ordinary fold\nkeeps $1/N$", edge=ORDINARY, size=7.3)

    box(0.55, 0.22, 4.2, 0.52,
        r"derived:  $\Delta W_{nhd}=\sum_l A_{nhl}\,\left(\sum_{n'} B_{n'ld}\right)$",
        edge=DERIVED, size=7.4)
    box(5.1, 0.22, 4.5, 0.52,
        r"ordinary:  $\Delta W_{nhd}=\sum_l A_{nhl}B_{nld}$    $\Rightarrow$ 12.5%",
        edge=ORDINARY, size=7.4)


# ──────────────────────────────────────────────── (b) the decision map

def panel_map(ax_l, ax_r, rp, table):
    """One cell per (tolerance, input family). Colour is the verdict, not the error."""
    fams = list(rp.keys())
    tols = [r["tol"] for r in table]
    split = 1 if fams and fams[0] == "real" else 0   # real row is set apart

    for ax, rule, title in ((ax_l, "derived", "correct fold (derived)"),
                            (ax_r, "ordinary", "defective fold (ordinary)")):
        ax.set_xlim(-0.5, len(tols) - 0.5)
        ax.set_ylim(len(fams) - 0.5, -0.5)
        ax.set_xticks(range(len(tols)))
        ax.set_xticklabels([f"$10^{{{int(round(__import__('math').log10(t)))}}}$"
                            for t in tols], fontsize=7.2)
        ax.set_yticks(range(len(fams)))
        ax.set_xlabel("gate tolerance", fontsize=7.8)
        ax.set_title(title, fontsize=8.2, color=INK, pad=5)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)

        for j, fam in enumerate(fams):
            for i, t in enumerate(tols):
                err = rp[fam]["derived_max"] if rule == "derived" else rp[fam]["ordinary_min"]
                ok = err <= t
                ax.add_patch(Rectangle((i - 0.45, j - 0.40), 0.90, 0.80,
                                       facecolor=ACCEPT_FILL if ok else REFUSE_FILL,
                                       edgecolor=DERIVED if ok else ORDINARY,
                                       linewidth=0.6, zorder=2))
                ax.text(i, j, "✓" if ok else "✗", ha="center", va="center",
                        fontsize=7.6, family=GLYPH,
                        color=DERIVED if ok else ORDINARY, zorder=3)
        if split:
            ax.axhline(split - 0.5, color=MUTED, lw=0.8, zorder=1)

    ax_l.set_yticklabels([PRETTY.get(f, f) for f in fams], fontsize=7.3)
    for lab, fam in zip(ax_l.get_yticklabels(), fams):
        if fam == "real":
            lab.set_fontweight("bold")
            lab.set_color(INK)
    ax_r.set_yticklabels([])
    ax_l.text(-0.012, 1.0, "b", transform=ax_l.transAxes, fontsize=11,
              fontweight="bold", va="bottom", ha="right")

    # what the eye should take away, written once under each block
    # Say what the map shows, not what would have been tidier. The boundary is not
    # perfectly vertical: three rows survive one column further because their round-off
    # happens to be smaller. That is still a statement about float32, not about the input.
    ax_l.text(0.5, -0.20, "the boundary sits in the float32 round-off region\n"
              "and shifts by at most one column across inputs",
              transform=ax_l.transAxes, ha="center", va="top", fontsize=7.4,
              color=INK, linespacing=1.4)
    ax_r.text(0.5, -0.20, "no boundary at all:\nno tolerance accepts it, under any input",
              transform=ax_r.transAxes, ha="center", va="top", fontsize=7.4,
              color=INK, linespacing=1.4)


# ─────────────────────────────────── (c) the gate on the artifact that shipped

def panel_artifact(ax, gate, ident, sweep):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.75)
    ax.axis("off")
    ax.text(0.0, 2.68, "c", fontsize=11, fontweight="bold", va="top")

    def rbox(x, y, w, h, text, edge, face="none", size=7.4, weight="normal", color=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.06",
                                    facecolor=face, edgecolor=edge, linewidth=0.8, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                zorder=3, fontweight=weight, color=color, linespacing=1.4)

    def arrow(x0, y0, x1, y1, color=MUTED):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=8, linewidth=0.9, color=color, zorder=2))

    rbox(0.0, 1.05, 2.5, 0.72,
         "E7 grounded v1\ncheckpoint\n18 layers, real adapters", MUTED, size=7.3)

    arrow(2.55, 1.56, 3.35, 1.90)
    arrow(2.55, 1.26, 3.35, 0.92)

    rbox(3.4, 1.66, 2.35, 0.52, "fold with $W+AB$\n(the rule that shipped)",
         ORDINARY, size=7.3)
    rbox(3.4, 0.66, 2.35, 0.52, "fold with the rule the\nequation implies",
         DERIVED, size=7.3)

    arrow(5.8, 1.92, 6.45, 1.92)
    arrow(5.8, 0.92, 6.45, 0.92)
    rbox(6.5, 1.66, 0.95, 0.52, "gate", INK2, size=7.6, weight="bold")
    rbox(6.5, 0.66, 0.95, 0.52, "gate", INK2, size=7.6, weight="bold")

    arrow(7.5, 1.92, 8.05, 1.92)
    arrow(7.5, 0.92, 8.05, 0.92)

    r_ord = gate["ordinary"]["rel_error"]

    def stamp(y, glyph, label, detail, color, face):
        """Glyph in DejaVu (Nimbus Roman has no check mark), label in the body face."""
        ax.add_patch(FancyBboxPatch((8.1, y), 1.9, 0.60,
                                    boxstyle="round,pad=0.015,rounding_size=0.06",
                                    facecolor=face, edgecolor=color, linewidth=0.8, zorder=2))
        ax.text(8.38, y + 0.38, glyph, ha="center", va="center", fontsize=9.5,
                family=GLYPH, color=color, zorder=3)
        ax.text(8.56, y + 0.38, label, ha="left", va="center", fontsize=7.7,
                fontweight="bold", color=color, zorder=3)
        ax.text(9.05, y + 0.15, detail, ha="center", va="center", fontsize=7.2,
                color=INK2, zorder=3)

    stamp(1.62, "✗", "REFUSED", f"rel {r_ord:.2e}", ORDINARY, REFUSE_FILL)
    stamp(0.62, "✓", "ACCEPTED",
          f"rel $\\leq$ {sweep['worst_derived']:.1e}", DERIVED, ACCEPT_FILL)
    # the tie back to the real artifact
    m = ident["median"]
    ax.text(0.0, 0.42,
            "The bundle that shipped carries the upper branch's weights: its merged "
            f"$o_\\mathrm{{proj}}$ matches the ordinary fold to {m['shipped_vs_ordinary']:.3f} "
            f"and the derived fold only to {m['shipped_vs_derived']:.3f}.",
            fontsize=7.4, color=INK, va="top", ha="left")
    ax.text(0.0, 0.14,
            "Had the gate existed, that branch would not have produced a bundle at all.",
            fontsize=7.4, color=ORDINARY, va="top", ha="left", fontweight="bold")


# ─────────────────────────────────────────────────────────────────────── figure

def main():
    d = json.loads(DATA.read_text())
    probes = d["random_probes"]
    if REAL.exists():
        r = json.loads(REAL.read_text())
        # First row, because it is the one the reviewer asked about; the synthetic
        # families below it are the stress test around it.
        probes = {"real": {k: r[k] for k in
                           ("ordinary_min", "ordinary_med", "ordinary_max", "derived_max")},
                  **probes}
        print(f"  real activations: n={r['n']} from {r['frames']} frames x "
              f"{r['num_steps']} steps x {r['depth']} layers")

    fig = plt.figure(figsize=(7.16, 7.7))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.66, 1.50, 0.86],
                          width_ratios=[1, 1], hspace=0.50, wspace=0.08,
                          left=0.155, right=0.975, top=0.97, bottom=0.055)

    ax_a = fig.add_subplot(gs[0, :])
    panel_mechanism(ax_a)
    # The a-b gap is pure whitespace while the b-c gap carries the two captions, so the
    # single `hspace` cannot serve both. Drop (a) toward (b) after the fact.
    box = ax_a.get_position()
    ax_a.set_position([box.x0, box.y0 - 0.055, box.width, box.height])
    panel_map(fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]),
              probes, d["sweep"]["table"])
    panel_artifact(fig.add_subplot(gs[2, :]), d["real_gate"], d["identify"], d["sweep"])

    for ext in ("png", "pdf"):
        p = OUT_DIR / f"fig_gate_verdict.{ext}"
        fig.savefig(p, dpi=220 if ext == "png" else None, bbox_inches="tight")
        print(f"→ {p}")


if __name__ == "__main__":
    main()
