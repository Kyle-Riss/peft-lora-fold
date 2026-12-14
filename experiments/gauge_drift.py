"""Is rbar explained by the gauge freedom of openpi's lowering?

Reproduce:
    cd <training repository>
    JAX_PLATFORMS=cpu uv run python experiments/gauge_drift.py

The runtime output depends on B only through S = sum_n b[n].  The loss therefore cannot
see the individual slices, and

    dL/db[n] = dL/dS      -- identical for every n.

With any gradient-based optimiser whose state is driven by that gradient, every slice
receives the same update, so

    b[n](t) = b[n](0) + D(t)        D(t) common to all n.

That makes a sharp, falsifiable split.  Write b[n] = bbar + e[n] with sum_n e[n] = 0:

    common  c = ||bbar||_F      grows with training (it carries the learning signal)
    spread  s = sqrt(mean_n ||e[n]||_F^2)   is FROZEN at initialisation
                                            (decays monotonically under weight decay)

and rbar, which is what Theorem 1(d') needs, follows from the ratio alone.  So rbar is not
a free parameter: it is the ratio of accumulated common drift to initialisation noise.

PREDICTION (registered before looking): between two checkpoints of the same run, c rises
and s does not rise.  If s rises, the gauge account is wrong and rbar stays unexplained.

openpi initialises BOTH factors with the same normal(stddev=0.01) (lora.py LoRAConfig),
rather than zero-initialising B as standard LoRA does.  Under the account above that
initial noise is the ONLY source of slice asymmetry, so a zero-init B would give
rbar = 1 and rel = 1 - 1/N exactly, from step 0.
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rbar_distribution as R  # noqa: E402

OUT = (WORK / "xarm6_gauge_drift.json")

# Only runs with more than one step can test the prediction.
PAIRS = {
    "E6 v23 (2cam lora)":      ["e6_jax_checkpoints/pi05_magician_e6_lspeft/e6_2cam_lora_v23/10000",
                                "e6_jax_checkpoints/pi05_magician_e6_lspeft/e6_2cam_lora_v23/19999"],
    "E6 v34 (range floor)":    ["xarm6_archive_jax_checkpoints/pi05_e6_v34_rangefloor/e6_2cam_lora_v34/10000",
                                "xarm6_archive_jax_checkpoints/pi05_e6_v34_rangefloor/e6_2cam_lora_v34/19999"],
    "E6 v35 (loss weight)":    ["xarm6_archive_jax_checkpoints/pi05_e6_v35_lossweight/e6_2cam_lora_v35/10000",
                                "xarm6_archive_jax_checkpoints/pi05_e6_v35_lossweight/e6_2cam_lora_v35/19999"],
}


def decompose(b: np.ndarray) -> dict:
    """b: [layers, N, L, D] -> common / spread / rbar, median over layers."""
    rows = []
    for bl in b:                                   # [N, L, D]
        n = bl.shape[0]
        bbar = bl.mean(axis=0)
        e = bl - bbar
        c = float(np.linalg.norm(bbar))
        s = float(np.sqrt((np.linalg.norm(e, axis=(1, 2)) ** 2).mean()))
        S = bl.sum(axis=0)
        coh = float(np.linalg.norm(S) ** 2 / (np.linalg.norm(bl, axis=(1, 2)) ** 2).sum())
        rows.append({"common": c, "spread": s, "ratio": c / s,
                     "coherence": coh, "rbar": (coh - 1) / (n - 1)})
    return {k: float(np.median([r[k] for r in rows])) for k in rows[0]} | {"n_layers": len(rows)}


def main() -> None:
    print(__doc__.split("Reproduce")[0].strip())
    print()
    out = {}
    for run, paths in PAIRS.items():
        print(f"{run}")
        steps = []
        for rel in paths:
            p = R.EXT / rel
            if not p.exists():
                print(f"  (없음) {rel}")
                continue
            d = R.load_site(str(p))
            b = np.asarray(d["lora_b"], np.float64)
            step = int(rel.rsplit("/", 1)[1])
            steps.append({"step": step, **decompose(b)})
        if len(steps) < 2:
            print("  비교 불가\n")
            continue
        hdr = f"  {'step':>8}{'공통 c':>12}{'퍼짐 s':>12}{'c/s':>10}{'coherence':>12}{'rbar':>10}"
        print(hdr)
        for r in steps:
            print(f"  {r['step']:>8}{r['common']:>12.5f}{r['spread']:>12.5f}"
                  f"{r['ratio']:>10.4f}{r['coherence']:>12.4f}{r['rbar']:>10.5f}")
        a, z = steps[0], steps[-1]
        dc = (z["common"] / a["common"] - 1) * 100
        ds = (z["spread"] / a["spread"] - 1) * 100
        dr = (z["rbar"] / a["rbar"] - 1) * 100
        verdict = "예측대로 (s 안 오름)" if ds <= 0 else "🔴 예측 빗나감 (s 오름)"
        print(f"  {'변화':>8}{dc:>11.1f}%{ds:>11.1f}%{'':>10}{'':>12}{dr:>9.1f}%   {verdict}")
        print()
        out[run] = {"steps": steps, "delta_pct": {"common": dc, "spread": ds, "rbar": dr}}

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
