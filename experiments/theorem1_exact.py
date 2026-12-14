"""Theorem 1 without the i.i.d. hypothesis: an exact identity in two measurable scalars.

Reproduce:
    cd <training repository>
    JAX_PLATFORMS=cpu uv run python experiments/theorem1_exact.py

Theorem 1(d) assumes B's orphan slices are independent, zero-mean and equal-variance, and
concludes `preserved -> 1/|O|` and `rel -> sqrt(1 - 1/|O|)`. Measured on trained adapters,
`preserved` matches 1/|O| to within half a percent at every |O|, while the relative error
sits consistently BELOW sqrt(1 - 1/|O|) -- by 7.8% at |O| = 2, falling to 3.1% at |O| = 16.
A limit theorem cannot say why one of its two conclusions is tight and the other is not.

Write the orphan slices of A and B as a[n] (H x L) and b[n] (L x D), S = sum_n b[n], and
let G[n] = a[n]^T a[n] be the Gram matrix of a[n]. Then, with no assumption whatsoever:

    delta_der[n] = a[n] S                 delta_ord[n] = a[n] b[n]

    <ord, der> = sum_n tr(b[n]^T G[n] S)                        =: Num
    <der, der> = sum_n tr(S^T G[n] S)                           =: D
    p          = Num / D                                        (`preserved`)
    ||ord - der||^2 = sum_n tr((b[n]-S)^T G[n] (b[n]-S))
                    = Q - 2 Num + D,       Q := sum_n tr(b[n]^T G[n] b[n])

    =>  rel^2 = Q/D - 2 p + 1 =: kappa - 2 p + 1                   (EXACT)

Two scalars decide everything: p and kappa = Q/D. The i.i.d. hypothesis makes both tend to
1/|O| -- p because G[n] loses its n-dependence, kappa because ||S||^2 -> |O| E||b||^2 --
and the identity then returns 1 - 1/|O|, recovering Theorem 1(d).

The two are not equally fragile, and that is the point:

    p = 1/|O| holds EXACTLY whenever G[n] does not depend on n, with no condition on B at
    all. Writing G[n] = Gbar + E[n] with sum_n E[n] = 0,

        p = (1/|O|) * [ 1 + sum_n tr(b[n]^T E[n] S) / tr(S^T Gbar S) ]

    so the only way p leaves 1/|O| is for the Gram deviations of A to correlate with B's
    slices in that bilinear form. Nothing makes them.

    kappa has no such protection. Positive correlation between the slices of B makes
    ||S||^2 larger than |O| E||b||^2, which pushes kappa BELOW 1/|O| and therefore the
    relative error below sqrt(1 - 1/|O|). The measured shortfall is this and only this.

This script checks the identity and both limits on the real adapters.
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
import re
import struct
from pathlib import Path

import numpy as np

ROOT = WORK
OUT = ROOT / "xarm6_theorem1_exact.json"
RUNTIME = ROOT / "xarm6_bundle_v1_fixed"
N16 = (WORK / "n16" / "trained.npz")
PREFIX = "paligemma_with_expert.gemma_expert.model.layers"
N_HEADS, HEAD_DIM, WIDTH, RANK = 8, 256, 1024, 16


def _read_all(path: Path):
    f = (path / "model.safetensors").open("rb")
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    base = 8 + n

    def get(key):
        spec = h[key]
        s, e = spec["data_offsets"]
        f.seek(base + s)
        raw = f.read(e - s)
        if spec["dtype"] == "BF16":
            arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        return arr.reshape(spec["shape"])

    depth = 1 + max(int(m.group(1)) for k in h
                    if (m := re.match(rf"{re.escape(PREFIX)}\.(\d+)\.self_attn\.o_lora_a$", k)))
    out = [(get(f"{PREFIX}.{i}.self_attn.o_lora_a").astype(np.float64),
            get(f"{PREFIX}.{i}.self_attn.o_lora_b").astype(np.float64)) for i in range(depth)]
    f.close()
    return out


def scalars(a, b):
    """p, kappa, and the exact/measured relative errors for one operator."""
    S = b.sum(axis=0)
    G = np.stack([ai.T @ ai for ai in a])                                   # [N, L, L]
    Num = sum(float(np.trace(b[n].T @ G[n] @ S)) for n in range(len(a)))
    D = sum(float(np.trace(S.T @ G[n] @ S)) for n in range(len(a)))
    Q = sum(float(np.trace(b[n].T @ G[n] @ b[n])) for n in range(len(a)))
    p, kappa = Num / D, Q / D

    d_der = np.einsum("nhl,ld->nhd", a, S)
    d_ord = np.einsum("nhl,nld->nhd", a, b)
    rel = float(np.linalg.norm(d_ord - d_der) / np.linalg.norm(d_der))

    Gbar = G.mean(axis=0)
    E = G - Gbar
    corr = sum(float(np.trace(b[n].T @ E[n] @ S)) for n in range(len(a)))
    denom_bar = float(np.trace(S.T @ Gbar @ S))
    # ||S||^2 vs |O| * mean ||b[n]||^2, both in the Gbar inner product
    S_energy = denom_bar
    b_energy = sum(float(np.trace(b[n].T @ Gbar @ b[n])) for n in range(len(a)))
    return {
        "N": int(len(a)), "p": p, "kappa": kappa,
        "rel_measured": rel,
        "rel_from_identity": float(np.sqrt(max(kappa - 2 * p + 1, 0.0))),
        "p_correction_term": corr / denom_bar,
        "coherence": S_energy / b_energy,          # = 1 for orthogonal slices
        "inv_N": 1 / len(a),
        "sqrt_1_minus_inv_N": float(np.sqrt(1 - 1 / len(a))),
    }


def main():
    print(__doc__.split("Reproduce")[0].strip())
    print()
    rows = {}

    layers = _read_all(RUNTIME)
    for tag, sel in (("N=8  (pi0.5 action expert, 18 layers)", slice(0, 8)),
                     ("N=4  (first 4 heads)", slice(0, 4)),
                     ("N=2  (first 2 heads)", slice(0, 2))):
        per = [scalars(a[sel], b[sel]) for a, b in layers]
        rows[tag] = per

    if N16.exists():
        d = np.load(N16)
        A, B = d["lora_a"].astype(np.float64), d["lora_b"].astype(np.float64)
        rows["N=16 (SigLIP, 5 blocks)"] = [scalars(A[j], B[j]) for j in range(A.shape[0])]

    hdr = (f"{'operator':<36}{'p':>9}{'1/N':>9}{'kappa':>9}{'rel meas':>10}"
           f"{'identity':>10}{'sqrt(1-1/N)':>13}{'coherence':>11}")
    print(hdr); print("-" * len(hdr))
    summary = {}
    for tag, per in rows.items():
        m = {k: float(np.median([r[k] for r in per])) for k in per[0]}
        summary[tag] = {"median": m, "n": len(per),
                        "max_identity_gap": float(max(abs(r["rel_measured"] - r["rel_from_identity"])
                                                      for r in per)),
                        "max_abs_p_correction": float(max(abs(r["p_correction_term"]) for r in per))}
        print(f"{tag:<36}{m['p']:>9.5f}{m['inv_N']:>9.5f}{m['kappa']:>9.5f}"
              f"{m['rel_measured']:>10.5f}{m['rel_from_identity']:>10.5f}"
              f"{m['sqrt_1_minus_inv_N']:>13.5f}{m['coherence']:>11.4f}")
    print()
    print("  identity check  max |rel_measured - sqrt(kappa - 2p + 1)| over every operator:")
    for tag, s in summary.items():
        print(f"    {tag:<36}{s['max_identity_gap']:.3e}")
    print()
    print("  p's correction term, max |sum_n tr(b^T E_n S) / tr(S^T Gbar S)|:")
    for tag, s in summary.items():
        print(f"    {tag:<36}{s['max_abs_p_correction']:.3e}")
    print()
    print("  coherence = ||S||^2_Gbar / sum_n ||b[n]||^2_Gbar.  1 means orthogonal slices")
    print("  (the i.i.d. case, kappa = 1/N). Above 1 means constructive correlation, which")
    print("  is what pushes kappa below 1/N and the relative error below sqrt(1 - 1/N).")

    OUT.write_text(json.dumps({"summary": summary, "per_operator": rows}, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
