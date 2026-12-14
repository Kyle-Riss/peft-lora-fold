"""Section 2.2 -- the structural description of the defective increment.

Reproduce:
    cd <training repository>
    JAX_PLATFORMS=cpu uv run python experiments/structure_norm_rank.py

Two descriptions of how the defective fold differs from the correct one, both read
straight out of the trained adapter of the E7 action expert (N=8, H=256, D=1024,
rank 16, 18 layers).  Inputs are the bf16 values stored in the checkpoint, promoted
to float64; every arithmetic step is float64, so cross-arm comparison beyond about
four digits is not meaningful.

1. Norm split.  The correct increment is dW_der[n] = a[n] S with S = sum_m b[m];
   the defective one keeps only the diagonal term, dW_ord[n] = a[n] b[n].  We report
   the diagonal and the cross term, each relative to the correct increment.  These
   are not new quantities: the diagonal ratio is sqrt(kappa) and the cross ratio is
   the relative error of Theorem 1(d'), so this is the same pair of scalars under a
   different name.

2. Effective rank.  "Effective rank" here means the PARTICIPATION RATIO of the
   squared singular values, exp(-sum p_i log p_i) with p_i = s_i^2 / sum s_j^2, of
   the increment flattened to (N*H, D).  The stable rank ||.||_F^2 / ||.||_2^2 and
   the numerical rank are reported alongside, because they give different numbers
   for the same tensors and the manuscript must say which one it quotes.
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import theorem1_exact as T  # noqa: E402

OUT = (WORK / "xarm6_structure_norm_rank.json")


def ranks(M: np.ndarray) -> dict:
    s = np.linalg.svd(M.reshape(-1, M.shape[-1]), compute_uv=False)
    p = s**2 / (s**2).sum()
    return {
        "participation_ratio": float(np.exp(-(p * np.log(p + 1e-300)).sum())),
        "stable_rank": float((s**2).sum() / s[0] ** 2),
        "numerical_rank": int((s > s[0] * 1e-10).sum()),
    }


def main() -> None:
    print(__doc__.split("Reproduce")[0].strip())
    print()
    layers = T._read_all(T.RUNTIME)
    per = []
    for a, b in layers:                                   # a [8,256,16]  b [8,16,1024]
        S = b.sum(axis=0)
        d_ord = np.einsum("nhl,nld->nhd", a, b)            # defective: per-head
        d_der = np.einsum("nhl,ld->nhd", a, S)             # correct: shared
        n_der = float(np.linalg.norm(d_der))
        per.append({
            "diag_over_correct": float(np.linalg.norm(d_ord) / n_der),
            "cross_over_correct": float(np.linalg.norm(d_der - d_ord) / n_der),
            "correct": ranks(d_der),
            "defective": ranks(d_ord),
        })

    def med(path):
        def get(r):
            for k in path.split("."):
                r = r[k]
            return r
        return float(np.median([get(r) for r in per]))

    summary = {
        "n_layers": len(per),
        "norm": {"diag_over_correct": med("diag_over_correct"),
                 "cross_over_correct": med("cross_over_correct")},
        "effective_rank": {
            "participation_ratio": {"correct": med("correct.participation_ratio"),
                                    "defective": med("defective.participation_ratio")},
            "stable_rank": {"correct": med("correct.stable_rank"),
                            "defective": med("defective.stable_rank")},
            "numerical_rank": {"correct": med("correct.numerical_rank"),
                               "defective": med("defective.numerical_rank")},
        },
        "aggregation": "median over the 18 expert layers",
        "input_precision": "bf16 checkpoint values promoted to float64",
    }

    print(f"norm split, median over {len(per)} layers")
    print(f"  diagonal  ||dW_ord|| / ||dW_der||            {summary['norm']['diag_over_correct']:.4f}"
          "   (= sqrt(kappa))")
    print(f"  cross     ||dW_der - dW_ord|| / ||dW_der||   {summary['norm']['cross_over_correct']:.4f}"
          "   (= relative error)")
    print()
    print(f"{'effective rank, median':<42}{'correct':>10}{'defective':>12}")
    for k, lab in (("participation_ratio", "participation ratio  exp(entropy)"),
                   ("stable_rank", "stable rank  ||.||_F^2/||.||_2^2"),
                   ("numerical_rank", "numerical rank")):
        v = summary["effective_rank"][k]
        print(f"  {lab:<40}{v['correct']:>10.2f}{v['defective']:>12.2f}")
    print()
    print("  the manuscript quotes the participation ratio. The other two are listed so")
    print("  that the definition cannot be mistaken for them.")

    OUT.write_text(json.dumps({"summary": summary, "per_layer": per}, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
