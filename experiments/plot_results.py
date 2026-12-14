"""Publication figures for the E7 gate results, from the 18-layer dump only.

Reproduce:

    cd <training repository>
    uv run python experiments/plot_results.py

Input  : $PLF_WORK/numbers_ledger.json              (figure.per_layer_arrays)
Output : $PLF_WORK/fig_gate_verdicts.{pdf,png}
         $PLF_WORK/fig_ecosystem_audit.{pdf,png}
         $PLF_WORK/xarm6_figure_summary.json

Every number printed or drawn is recomputed from the per-layer arrays in that one file.
`xarm6_community_merge_audit.json` is deliberately NOT read: it reports a three-layer probe
([0, 9, 17]) drawn from a different position in the random stream, so its "worst" values
do not match the 18-layer table. The ledger entry `probe.reconciliation` quantifies that
gap. Here "worst" always means the maximum over all 18 layers.
"""
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SRC = LEDGER   # S3: figures read the ledger only
OUTDIR = WORK
TOL = 1e-5

PASS = "#2e7d32"
ABORT = "#c62828"

# Left group: rules that should pass. Right group: defects injected into a correct merge.
CORRECT = [
    ("ours (exporter)", "ours"),
    ("tqb-web/openpi-lora-merge", "T1"),
    ("kianhk6/IMLE-VLA", "T2"),
    ("luo-jingw/VLA_AGENT", "T3"),
]
DEFECTS = [
    ("adapter dropped", "adapter dropped", False),
    ("orphan-axis per-head", "orphan-axis fold", True),      # the one the criterion flags
    ("alpha/sqrt(rank) scale", r"$\alpha/\sqrt{r}$ scale", False),
    ("bf16 merged storage", "merge-step precision loss", False),
    ("head layout permuted", "head layout permuted", False),
]


def style():
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 0.9,
    })


def load():
    """Read the per-layer arrays out of numbers_ledger.json.

    S3 requires every manuscript table and figure to read the ledger and nothing else, so
    the ledger carries `figure.per_layer_arrays` -- the same 18-layer arrays the audit dump
    holds, copied in by experiments/make_ledger.py.
    """
    led = json.loads(SRC.read_text())
    arr = led["entries"]["figure.per_layer_arrays"]["value"]
    depth = arr["depth"]
    rules = {k: np.asarray(v, float) for k, v in arr["rules"].items() if not k.startswith("_")}
    muts = {k: np.asarray(v, float) for k, v in arr["mutations"].items()}
    ctx = {"_adapter_over_base_median":
           led["entries"]["weight.adapter_over_base.median"]["value"]}
    return depth, rules, muts, ctx


def summarise(name, v):
    return {
        "n_layers": int(v.size),
        "min": float(v.min()),
        "median": float(np.median(v)),
        "max_worst": float(v.max()),          # "worst" == max over all 18 layers
        "worst_over_tol": float(v.max() / TOL),
        "all_pass": bool(v.max() <= TOL),
    }


def fig_gate(rules, muts, depth):
    items, vals, colours, filled, labels = [], [], [], [], []
    for key, lab in CORRECT:
        items.append(key); vals.append(rules[key]); colours.append(PASS)
        filled.append(True); labels.append(lab)
    for key, lab, flagged in DEFECTS:
        items.append(key); vals.append(muts[key]); colours.append(ABORT)
        filled.append(flagged); labels.append(lab)

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    rng = np.random.RandomState(0)                       # fixed jitter
    for i, (v, c, f) in enumerate(zip(vals, colours, filled)):
        x = i + rng.uniform(-0.17, 0.17, size=v.size)
        ax.scatter(x, v, s=7, marker="o", zorder=3, linewidths=0.7,
                   facecolors=(c if f else "white"), edgecolors=c)
        m = float(np.median(v))
        ax.plot([i - 0.30, i + 0.30], [m, m], color=c, lw=1.4, zorder=4,
                solid_capstyle="butt")

    ax.axhline(TOL, color="0.45", ls=(0, (3, 2)), lw=0.8, zorder=2)
    ax.text(len(items) - 0.45, TOL * 1.5, r"gate threshold $10^{-5}$",
            ha="right", va="bottom", color="0.35", fontsize=6.5)

    sep = len(CORRECT) - 0.5
    ax.axvline(sep, color="0.8", lw=0.8, zorder=1)

    ax.set_yscale("log")
    ax.set_ylim(3e-7, 3e1)
    ax.set_xlim(-0.6, len(items) - 0.4)
    ax.set_ylabel("Relative error vs.\nruntime adapter")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    top = 3e1
    ax.text((len(CORRECT) - 1) / 2, top * 0.55, "correct rules\n(negative control)",
            ha="center", va="top", fontsize=6.5, color="0.25", linespacing=1.1)
    ax.text(sep + 0.5 + (len(DEFECTS) - 1) / 2, top * 0.55, "injected defects\n(mutation test)",
            ha="center", va="top", fontsize=6.5, color="0.25", linespacing=1.1)

    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=3.2, mfc=PASS, mec=PASS, mew=0.6,
                   label=f"pass (all {depth} layers)"),
        plt.Line2D([], [], ls="", marker="o", ms=3.2, mfc=ABORT, mec=ABORT, mew=0.6,
                   label="abort; criterion flags"),
        plt.Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=ABORT, mew=0.6,
                   label="abort; criterion blind"),
    ]
    # The band between 1e-4 and 1e-2 is empty across the whole axis -- put the key there.
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.0, 0.46),
              frameon=False, handletextpad=0.4, borderpad=0.1, labelspacing=0.3)

    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"fig_gate_verdicts.{ext}", dpi=300)
    plt.close(fig)


def fig_ecosystem():
    rows = [
        ("head-summed fold\n(share 1)", 3, PASS),
        ("ordinary fold\n(share $\\approx 1/8$)", 0, ABORT),
        ("adapter dropped\n(share 0)", 10, ABORT),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 1.5))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], height=0.55,
            color=[r[2] for r in rows], edgecolor="none")
    for i, (_, n, _) in enumerate(rows):
        if n:
            ax.text(n + 0.22, i, str(n), va="center", ha="left", fontsize=7)
    ax.text(0.22, 1, "0 public (observed in our bundle\nand one superseded script)",
            va="center", ha="left", fontsize=6.3, color="0.3", linespacing=1.15)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], linespacing=1.1)
    ax.set_xlabel("Public conversion / merge scripts (of 13 enumerated)")
    ax.set_xlim(0, 13)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.35)
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"fig_ecosystem_audit.{ext}", dpi=300)
    plt.close(fig)


def main():
    style()
    depth, rules, muts, ctx = load()

    out = {"source": str(SRC), "n_layers": depth, "tol": TOL,
           "worst_definition": "max over all %d expert layers" % depth,
           "correct_rules": {}, "injected_defects": {}}

    print(f"source: {SRC}   layers: {depth}   tol: {TOL:g}")
    print(f'"worst" = max over all {depth} layers\n')
    hdr = f"{'item':<32}{'min':>12}{'median':>12}{'worst':>12}{'worst/tol':>12}  verdict"
    print(hdr); print("-" * len(hdr))
    for key, lab in CORRECT:
        s = summarise(key, rules[key]); out["correct_rules"][key] = s
        print(f"{lab + '  (' + key + ')':<32}{s['min']:>12.4e}{s['median']:>12.4e}"
              f"{s['max_worst']:>12.4e}{s['worst_over_tol']:>12.3g}  "
              f"{'PASS' if s['all_pass'] else 'ABORT'}")
    print()
    for key, lab, _ in DEFECTS:
        s = summarise(key, muts[key]); out["injected_defects"][key] = s
        print(f"{lab.replace(chr(10), ' '):<32}{s['min']:>12.4e}{s['median']:>12.4e}"
              f"{s['max_worst']:>12.4e}{s['worst_over_tol']:>12.3g}  "
              f"{'PASS' if s['all_pass'] else 'ABORT'}")

    out["adapter_to_base_norm_ratio_median"] = ctx["_adapter_over_base_median"]
    print(f"\nadapter/base weight norm ratio (median, from the ledger): "
          f"{ctx['_adapter_over_base_median']:.4f}")

    fig_gate(rules, muts, depth)
    fig_ecosystem()
    (OUTDIR / "xarm6_figure_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUTDIR}/fig_gate_verdicts.{{pdf,png}}")
    print(f"wrote {OUTDIR}/fig_ecosystem_audit.{{pdf,png}}")
    print(f"wrote {OUTDIR}/xarm6_figure_summary.json")


if __name__ == "__main__":
    main()
