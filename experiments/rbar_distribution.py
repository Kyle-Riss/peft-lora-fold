"""Is rbar a property of one run, or of the model family?

Reproduce:
    cd <training repository>
    JAX_PLATFORMS=cpu uv run python experiments/rbar_distribution.py

Theorem 1(d') writes the fold error exactly as `rel^2 = kappa - 2p + 1`. With G[n] taken
n-independent, pure algebra gives

    coherence = ||S||^2 / sum_n ||b[n]||^2 = 1 + (|O| - 1) * rbar
    kappa     = 1 / (|O| * coherence)
    =>  rel^2 = 1 / (|O| (1 + (|O|-1) rbar)) - 2/|O| + 1

where rbar is the mean pairwise correlation of B's orphan slices, measured in the Gbar
inner product. rbar = 0 recovers Theorem 1(d). On one checkpoint rbar came out almost
|O|-independent (0.1818 / 0.1754 / 0.1754 at |O| = 2 / 4 / 8), so one scalar measured at
|O| = 8 predicted the other two to 0.26% and 0.02%.

One checkpoint cannot tell whether that scalar is a property of the run or of the family.
This sweeps every LoRA checkpoint on disk -- both embodiments, xArm6 (E7) and Dobot E6 --
and asks three things:

    (1) how wide is the distribution of rbar across checkpoints?
    (2) is it |O|-independent in every one of them, or only in the first?
    (3) does ONE family-level rbar predict each checkpoint's measured error, or does each
        checkpoint need its own?

(3) is the one that decides the claim. If a single number works, rbar is a property of the
architecture and task family. If not, it is a per-run measurement and must be reported as
one.
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

EXT = ARCHIVE
OUT = (WORK / "xarm6_rbar_distribution.json")
SITE = ("PaliGemma", "llm", "layers", "attn", "attn_vec_einsum_1")
N16 = (WORK / "n16" / "trained.npz")


# Walking the whole external volume raises OSError errno 5 on
# `Dobot/xArm-VLA-collect/74`, so the checkpoints are listed explicitly instead of
# globbed. The list came from a `find` that completed before that directory was reached.
ROOTS = [
    "xarm6_archive_jax_checkpoints/pi05_xarm6_grounded_lora/xarm6_grounded_v1/19999",
    "xarm6_archive_jax_checkpoints/pi05_xarm6_grounded_v2_lora/xarm6_grounded_v2/19999",
    "xarm6_archive_jax_checkpoints/pi05_xarm6_v2_120_lora/xarm6_v2_120_v1/30000",
    "xarm6_archive_jax_checkpoints/pi05_e6_v34_rangefloor/e6_2cam_lora_v34/10000",
    "xarm6_archive_jax_checkpoints/pi05_e6_v34_rangefloor/e6_2cam_lora_v34/19999",
    "xarm6_archive_jax_checkpoints/pi05_e6_v35_lossweight/e6_2cam_lora_v35/10000",
    "xarm6_archive_jax_checkpoints/pi05_e6_v35_lossweight/e6_2cam_lora_v35/19999",
    "e6_jax_checkpoints/pi05_magician_e6_lspeft/e6_2cam_lora_v23/10000",
    "e6_jax_checkpoints/pi05_magician_e6_lspeft/e6_2cam_lora_v23/19999",
    "e6e7_from_local_20260831/pi05_e6_v36_zscore/e6_2cam_lora_v36/19999",
    "e6e7_from_local_20260831/pi05_e6_v40_holdout_base/e6_holdout_v40/19999",
    "e6e7_from_local_20260831/pi05_e6_v43_holdout_taskmetric/e6_holdout_v43/19999",
    "e6e7_from_local_20260831/pi05_e6_v44_valcurve/e6_valcurve_v44/19999",
    "e6e7_from_local_20260831/pi05_e6_v45_acccurve/e6_acccurve_v45/19999",
    "e6e7_from_local_20260831/pi05_xarm6_v2_120_camid/xarm6_camid_v1/5999",
    "e6e7_from_local_20260831/pi05_xarm6_v2_120_camoff/xarm6_camoff_v1/5999",
    "e6e7_from_local_20260831/pi05_xarm6_v2_120_forced/xarm6_forced_v1/5999",
    "e6e7_from_local_20260831/pi05_xarm6_v2_120_nocommit/xarm6_nocommit_v1/5999",
    "e6e7_from_local_20260831/pi05_xarm6_v2_120_qg/xarm6_qg_v1/5999",
    "e6e7_from_local_20260831/pi05_xarm6_v2_120_qg_aux/xarm6_qg_aux_v1/5999",
    "e6e7_from_local_20260831/pi05_xarm6_v2_120_sgrel/sgrel_v1/5999",
]


def discover():
    """The checkpoints listed in ROOTS that are actually readable."""
    out = []
    for rel in ROOTS:
        p = EXT / rel / "params"
        try:
            if not p.is_dir():
                continue
        except OSError as exc:
            print(f"  unreadable: {rel} ({exc.strerror})")
            continue
        parts = rel.split("/")
        cfg, run, step = parts[1], parts[2], parts[3]
        emb = "Dobot E6" if "_e6_" in cfg else "xArm6"
        out.append({"embodiment": emb, "config": cfg, "run": run,
                    "step": int(step) if step.isdigit() else step, "path": str(p)})
    return out


def load_site(path):
    """Read only the two LoRA tensors, not the whole 12 GB tree.

    `restore_params` reads every parameter, which over the NTFS-fuse mount runs at about
    20 MB/s -- ten minutes per checkpoint to extract 3 MB. Orbax's PLACEHOLDER lets the
    target tree keep its full structure while deserialising only the chosen leaves, which
    takes 0.2 s instead.
    """
    import jax
    import orbax.checkpoint as ocp

    ck = ocp.PyTreeCheckpointer()
    meta = ck.metadata(path)

    def build(node, trail=()):
        if hasattr(node, "items"):
            return {k: build(v, trail + (k,)) for k, v in node.items()}
        wanted = (len(trail) >= 7 and trail[1:6] == SITE
                  and trail[6] in ("lora_a", "lora_b"))
        if wanted:
            return jax.ShapeDtypeStruct(tuple(node.shape), np.dtype("float32"))
        return ocp.PLACEHOLDER

    try:
        r = ck.restore(path, item=build(meta))
    except Exception:                                               # noqa: BLE001
        return None
    node = r.get("params", r)
    for k in SITE:
        if k not in node:
            return None
        node = node[k]
    if "lora_a" not in node:
        return None

    def arr(x):
        x = x["value"] if isinstance(x, dict) and "value" in x else x
        return np.asarray(x, np.float64)

    return arr(node["lora_a"]), arr(node["lora_b"])


def stats(a, b):
    """rbar, coherence and the exact rel for one operator at this |O|."""
    N = len(a)
    Gb = np.stack([ai.T @ ai for ai in a]).mean(axis=0)
    self_e = np.array([float(np.trace(b[k].T @ Gb @ b[k])) for k in range(N)])
    S = b.sum(axis=0)
    tot = float(np.trace(S.T @ Gb @ S))
    coh = tot / self_e.sum()
    rbar = (tot - self_e.sum()) / ((N - 1) * self_e.sum()) if N > 1 else float("nan")
    d_der = np.einsum("nhl,ld->nhd", a, S)
    d_ord = np.einsum("nhl,nld->nhd", a, b)
    rel = float(np.linalg.norm(d_ord - d_der) / np.linalg.norm(d_der))

    # Operator level, adapter-relative -- what the gate actually thresholds.
    # Same probe as assert_merge_parity: RandomState(0), B = T = 2.
    rng = np.random.RandomState(0)
    x = rng.standard_normal((2, 2, len(a), a.shape[1]))
    y_rt = np.einsum("BTNH,NHD->BTD", x, d_der)
    y_ord = np.einsum("BTNH,NHD->BTD", x, d_ord)
    rel_op = float(np.linalg.norm(y_ord - y_rt) / np.linalg.norm(y_rt))
    return {"rbar": float(rbar), "coherence": float(coh), "rel": rel,
            "rel_operator_adapter": rel_op}


def predict(N, rbar):
    return float(np.sqrt(max(1 / (N * (1 + (N - 1) * rbar)) - 2 / N + 1, 0.0)))


def main():
    print(__doc__.split("Reproduce")[0].strip())
    print()
    cks = discover()
    print(f"found {len(cks)} candidate checkpoints")
    rows = []
    for c in cks:
        t0 = time.time()
        try:
            got = load_site(c["path"])
        except Exception as exc:                                        # noqa: BLE001
            print(f"  skip {c['config']}/{c['step']}: {type(exc).__name__}")
            continue
        if got is None:
            continue
        a, b = got
        per = {}
        for N in (2, 4, 8):
            s = [stats(a[l][:N], b[l][:N]) for l in range(a.shape[0])]
            per[N] = {k: float(np.median([x[k] for x in s])) for k in s[0]}
        rows.append({**c, "depth": int(a.shape[0]), "per_O": per,
                     "load_s": round(time.time() - t0, 1)})
        print(f"  {c['embodiment']:<9} {c['config']:<34} step {str(c['step']):>6}  "
              f"rbar {per[8]['rbar']:.5f}  rel(wt) {per[8]['rel']:.5f}  "
              f"gate {per[8]['rel_operator_adapter']:.5f} "
              f"({per[8]['rel_operator_adapter']/1e-5:,.0f}x) "
              f"{'ABORT' if per[8]['rel_operator_adapter']>1e-5 else 'PASS'}", flush=True)

    if N16.exists():
        d = np.load(N16)
        A, B = d["lora_a"].astype(np.float64), d["lora_b"].astype(np.float64)
        s = [stats(A[j], B[j]) for j in range(A.shape[0])]
        n16 = {k: float(np.median([x[k] for x in s])) for k in s[0]}
        print(f"  {'SigLIP':<9} {'N=16, our controlled experiment':<34} {'':>11}  "
              f"rbar {n16['rbar']:.5f}  rel(wt) {n16['rel']:.5f}  "
              f"gate {n16['rel_operator_adapter']:.5f}")
    else:
        n16 = None

    print()
    print("(0) gate verdict at the operator level, adapter-relative, per embodiment")
    print("-" * 72)
    for emb in ("xArm6", "Dobot E6"):
        v = np.array([r["per_O"][8]["rel_operator_adapter"] for r in rows
                      if r["embodiment"] == emb])
        if not v.size:
            continue
        print(f"  {emb:<10} n={v.size:<3} min {v.min():.5f}  median {np.median(v):.5f}  "
              f"worst {v.max():.5f}   {v.max()/1e-5:,.0f}x tol   "
              f"{'ABORT' if v.max() > 1e-5 else 'PASS'} in {int((v > 1e-5).sum())}/{v.size}")
    print()
    print("(1) distribution of rbar at |O| = 8")
    print("-" * 72)
    summary = {}
    for emb in ("xArm6", "Dobot E6"):
        v = np.array([r["per_O"][8]["rbar"] for r in rows if r["embodiment"] == emb])
        if not v.size:
            continue
        summary[emb] = {"n": int(v.size), "min": float(v.min()), "median": float(np.median(v)),
                        "max": float(v.max()), "sd": float(v.std()),
                        "spread_pct": float((v.max() - v.min()) / np.median(v) * 100)}
        print(f"  {emb:<10} n={v.size:<3} min {v.min():.5f}  median {np.median(v):.5f}  "
              f"max {v.max():.5f}  sd {v.std():.5f}  spread {summary[emb]['spread_pct']:.1f}%")
    allv = np.array([r["per_O"][8]["rbar"] for r in rows])
    summary["all"] = {"n": int(allv.size), "min": float(allv.min()),
                      "median": float(np.median(allv)), "max": float(allv.max()),
                      "sd": float(allv.std())}
    print(f"  {'both':<10} n={allv.size:<3} min {allv.min():.5f}  median {np.median(allv):.5f}  "
          f"max {allv.max():.5f}  sd {allv.std():.5f}")

    print()
    print("(2) is rbar |O|-independent inside each checkpoint?")
    print("-" * 72)
    dev = []
    for r in rows:
        d = abs(r["per_O"][4]["rbar"] - r["per_O"][8]["rbar"]) / r["per_O"][8]["rbar"] * 100
        dev.append(d)
    print(f"  |rbar(|O|=4) - rbar(|O|=8)| / rbar(|O|=8):  median {np.median(dev):.2f}%  "
          f"max {max(dev):.2f}%   (n={len(dev)})")
    dev2 = [abs(r["per_O"][2]["rbar"] - r["per_O"][8]["rbar"]) / r["per_O"][8]["rbar"] * 100
            for r in rows]
    print(f"  |rbar(|O|=2) - rbar(|O|=8)| / rbar(|O|=8):  median {np.median(dev2):.2f}%  "
          f"max {max(dev2):.2f}%")

    print()
    print("(3) ONE family rbar vs each checkpoint's own rbar")
    print("-" * 72)
    fam = float(np.median(allv))
    hdr = f"  {'|O|':>4}{'own rbar err':>15}{'family rbar err':>18}{'i.i.d. err':>13}"
    print(hdr)
    comp = {}
    for N in (2, 4, 8):
        own = [abs(predict(N, r["per_O"][8]["rbar"]) - r["per_O"][N]["rel"])
               / r["per_O"][N]["rel"] * 100 for r in rows]
        famE = [abs(predict(N, fam) - r["per_O"][N]["rel"]) / r["per_O"][N]["rel"] * 100
                for r in rows]
        iid = [abs(np.sqrt(1 - 1 / N) - r["per_O"][N]["rel"]) / r["per_O"][N]["rel"] * 100
               for r in rows]
        comp[N] = {"own_median": float(np.median(own)), "own_max": float(max(own)),
                   "family_median": float(np.median(famE)), "family_max": float(max(famE)),
                   "iid_median": float(np.median(iid))}
        print(f"  {N:>4}{np.median(own):>13.2f}%{np.median(famE):>16.2f}%{np.median(iid):>12.2f}%")
    print(f"  (family rbar = median over all {allv.size} checkpoints = {fam:.5f})")
    print(f"  worst-case family error: " +
          ", ".join(f"|O|={N} {comp[N]['family_max']:.2f}%" for N in (2, 4, 8)))

    OUT.write_text(json.dumps({"family_rbar": fam, "summary": summary,
                               "O_independence_pct": {"O4_vs_O8_median": float(np.median(dev)),
                                                      "O4_vs_O8_max": float(max(dev)),
                                                      "O2_vs_O8_median": float(np.median(dev2)),
                                                      "O2_vs_O8_max": float(max(dev2))},
                               "prediction": comp, "siglip_n16": n16,
                               "checkpoints": rows}, indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
