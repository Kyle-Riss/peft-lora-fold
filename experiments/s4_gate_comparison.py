"""S4 -- our merge-parity gate against the one that already exists in the wild.

Reproduce (CPU only):
    cd <training repository>
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= taskset -c 0-11 \
        uv run python experiments/s4_gate_comparison.py

`kianhk6/IMLE-VLA` (commit a6229cd, 2026-10-28) ships a merge-parity assertion at the same
tolerance we use, so "the first to check" is not a claim we can make. What is left to
measure is whether the two checks are equivalent. Eight defects are injected into a
correct merge and both gates are run on each.

Gate A reproduces openpi/scripts/merge_all_lora.py L68-87 as written: the reference
includes the base output, the norm is L-infinity, only layer 0 is probed, and the
equations live in a dict whose `gating_einsum` and `linear` entries are None, so those
sites are not checked at all.

Gate B is ours: adapter-relative Frobenius error, every layer, every fold site.

Predictions were registered in server_out/S4_preregistration.md before this ran.

Weights come from the JAX checkpoint rather than a bundle, because the bundle only
carries the attn_vec adapter while the checkpoint carries all five fold sites.
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
from pathlib import Path

import numpy as np

CKPT = (ARCHIVE / "xarm6_archive_jax_checkpoints/pi05_xarm6_grounded_lora/xarm6_grounded_v1/19999/params")
OUT = (WORK / "server_out/gate_comparison.json")

RANK, ALPHA = 16, 16.0
SCALING = ALPHA / RANK
TOL = 1e-5
DEPTH = 18

# site -> (base eqn in letters, correct-fold rule, whether openpi scales it)
SITES = {
    "q_einsum_1":        dict(eqn="BTD,NDH->BTNH",   scaled=True),
    "kv_einsum_1":       dict(eqn="BSD,CKDH->CBSKH", scaled=True),
    "attn_vec_einsum_1": dict(eqn="BTNH,NHD->BTD",   scaled=True),
    "gating_einsum":     dict(eqn="BTF,CFG->CBTG",   scaled=False),   # FeedForward._dot, no scaling
    "linear":            dict(eqn="BTG,GF->BTF",     scaled=False),
}
# IMLE-VLA's dict: these three have equations, gating_einsum and linear are None.
GATE_A_SITES = {"q_einsum_1", "kv_einsum_1", "attn_vec_einsum_1"}


def load():
    import openpi.models.model as _model

    p = _model.restore_params(CKPT, restore_type=np.ndarray)
    llm = p["PaliGemma"]["llm"]["layers"]
    g = {}
    for s in ("q_einsum_1", "kv_einsum_1", "attn_vec_einsum_1"):
        n = llm["attn"][s]
        g[s] = {k: np.asarray(n[k], np.float64) for k in ("w", "lora_a", "lora_b")}
    mlp = llm["mlp_1"]
    g["gating_einsum"] = {"w": np.asarray(mlp["gating_einsum"], np.float64),
                          "lora_a": np.asarray(mlp["gating_einsum_lora_a"], np.float64),
                          "lora_b": np.asarray(mlp["gating_einsum_lora_b"], np.float64)}
    g["linear"] = {"w": np.asarray(mlp["linear"], np.float64),
                   "lora_a": np.asarray(mlp["linear_lora_a"], np.float64),
                   "lora_b": np.asarray(mlp["linear_lora_b"], np.float64)}
    del p
    return g


# ───────────────────────────────────────────────── correct folds, per site

def fold_correct(site, a, b, scaling):
    """delta for one layer, the rule the runtime operator actually implements."""
    if site == "attn_vec_einsum_1":                 # (N,H,L) (N,L,D) -> orphan N on b
        return scaling * np.einsum("NHL,LD->NHD", a, b.sum(axis=0))
    if site == "q_einsum_1":                        # (N,D,L) (N,L,H) -> N is an output axis
        return scaling * np.einsum("NDL,NLH->NDH", a, b)
    if site == "kv_einsum_1":                       # (C,K,D,L) (C,K,L,H)
        return scaling * np.einsum("CKDL,CKLH->CKDH", a, b)
    if site == "gating_einsum":                     # (C,F,L) (C,L,G), no scaling in openpi
        return scaling * np.einsum("CFL,CLG->CFG", a, b)
    if site == "linear":                            # (G,L) (L,F)
        return scaling * np.einsum("GL,LF->GF", a, b)
    raise KeyError(site)


def runtime_adapter_out(site, x, a, b, scaling):
    """Two-stage adapter exactly as lora.Einsum / FeedForward._dot evaluate it."""
    if site == "attn_vec_einsum_1":
        return scaling * np.einsum("BTL,NLD->BTD", np.einsum("BTNH,NHL->BTL", x, a), b)
    if site == "q_einsum_1":
        return scaling * np.einsum("BTNL,NLH->BTNH", np.einsum("BTD,NDL->BTNL", x, a), b)
    if site == "kv_einsum_1":
        return scaling * np.einsum("CBSKL,CKLH->CBSKH", np.einsum("BSD,CKDL->CBSKL", x, a), b)
    if site == "gating_einsum":
        return scaling * np.einsum("CBTL,CLG->CBTG", np.einsum("BTF,CFL->CBTL", x, a), b)
    if site == "linear":
        return scaling * np.einsum("BTL,LF->BTF", np.einsum("BTG,GL->BTL", x, a), b)
    raise KeyError(site)


def make_x(site, w, rng, bt=2):
    if site == "attn_vec_einsum_1":
        return rng.standard_normal((bt, bt, w.shape[0], w.shape[1]))
    if site == "q_einsum_1":
        return rng.standard_normal((bt, bt, w.shape[1]))
    if site == "kv_einsum_1":
        return rng.standard_normal((bt, bt, w.shape[2]))
    if site == "gating_einsum":
        return rng.standard_normal((bt, bt, w.shape[1]))
    if site == "linear":
        return rng.standard_normal((bt, bt, w.shape[0]))
    raise KeyError(site)


def base_out(site, x, w):
    return np.einsum(SITES[site]["eqn"], x, w)


# ───────────────────────────────────────────────────────── defect injection

def deltas(g, defect):
    """{site: [delta per layer]} after applying `defect` to the correct merge."""
    out = {}
    for site, node in g.items():
        sc = SCALING if SITES[site]["scaled"] else 1.0
        per = []
        for l in range(DEPTH):
            a, b = node["lora_a"][l], node["lora_b"][l]
            d = fold_correct(site, a, b, sc)
            if site == "attn_vec_einsum_1":
                if defect == "1_adapter_dropped":
                    d = np.zeros_like(d)
                elif defect == "2_orphan_per_head":
                    d = sc * np.einsum("NHL,NLD->NHD", a, b)
                elif defect == "3_rslora_scaling":
                    d = (ALPHA / np.sqrt(RANK)) * np.einsum("NHL,LD->NHD", a, b.sum(axis=0))
                elif defect == "4_merge_step_bf16":
                    merged = (node["w"][l] + d).astype(np.float32)
                    bits = merged.view(np.uint32) & np.uint32(0xFFFF0000)
                    d = bits.view(np.float32).astype(np.float64) - node["w"][l]
                elif defect == "5_head_permuted":
                    d = d[::-1]
                elif defect == "6_orphan_layer9_only" and l == 9:
                    d = sc * np.einsum("NHL,NLD->NHD", a, b)
            elif site == "gating_einsum" and defect == "7_mlp_gating_scaled":
                # openpi's FeedForward._dot applies no scaling; this applies alpha/rank.
                # NOTE: this checkpoint has alpha == rank, so alpha/rank == 1.0 and the
                # injection is a no-op. Kept to record that the defect is vacuous here.
                d = d * SCALING
            elif site == "gating_einsum" and defect == "7b_mlp_gating_scaled_alpha32":
                # The same mistake on a config where it bites: alpha = 2 * rank.
                d = d * 2.0
            elif site == "linear" and defect == "8_mlp_linear_dropped":
                d = np.zeros_like(d)
            per.append(d)
        out[site] = per
    return out


# ─────────────────────────────────────────────────────────────── the gates

def gate_a(g, dl):
    """IMLE-VLA, L68-87 as written: layer 0, L-inf, base in the denominator, 3 sites."""
    rows, worst = [], 0.0
    for site in SITES:
        if site not in GATE_A_SITES:
            rows.append({"site": site, "checked": False, "reason": "eqns[site] is None"})
            continue
        w0, a0, b0 = g[site]["w"][0], g[site]["lora_a"][0], g[site]["lora_b"][0]
        sc = SCALING if SITES[site]["scaled"] else 1.0
        rng = np.random.RandomState(0)               # stand-in for jax.random.key(0)
        x = make_x(site, w0, rng, bt=3)
        y_lora = base_out(site, x, w0) + runtime_adapter_out(site, x, a0, b0, sc)
        y_merged = base_out(site, x, w0 + dl[site][0])
        err = float(np.max(np.abs(y_lora - y_merged)) / (np.max(np.abs(y_lora)) + 1e-9))
        worst = max(worst, err)
        rows.append({"site": site, "checked": True, "layer": 0, "err": err,
                     "verdict": "ABORT" if err >= TOL else "PASS"})
    return {"worst": worst, "over_tol": worst / TOL,
            "verdict": "ABORT" if worst >= TOL else "PASS", "per_site": rows}


def gate_b(g, dl):
    """Ours: adapter-relative Frobenius, every layer, every site."""
    rows, worst = [], 0.0
    for site in SITES:
        sc = SCALING if SITES[site]["scaled"] else 1.0
        errs = []
        for l in range(DEPTH):
            w, a, b = g[site]["w"][l], g[site]["lora_a"][l], g[site]["lora_b"][l]
            rng = np.random.RandomState(0)
            x = make_x(site, w, rng, bt=2)
            ref = runtime_adapter_out(site, x, a, b, sc)
            got = base_out(site, x, w + dl[site][l]) - base_out(site, x, w)
            errs.append(float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30)))
        e = np.array(errs)
        worst = max(worst, float(e.max()))
        rows.append({"site": site, "checked": True, "n_layers": DEPTH,
                     "min": float(e.min()), "median": float(np.median(e)),
                     "worst": float(e.max()),
                     "worst_layer": int(e.argmax()),
                     "verdict": "ABORT" if e.max() >= TOL else "PASS"})
    return {"worst": worst, "over_tol": worst / TOL,
            "verdict": "ABORT" if worst >= TOL else "PASS", "per_site": rows}


DEFECTS = ["0_correct", "1_adapter_dropped", "2_orphan_per_head", "3_rslora_scaling",
           "4_merge_step_bf16", "5_head_permuted", "6_orphan_layer9_only",
           "7_mlp_gating_scaled", "7b_mlp_gating_scaled_alpha32", "8_mlp_linear_dropped"]


def main():
    print(__doc__.split("Reproduce")[0].strip())
    print()
    g = load()
    print(f"loaded {len(g)} fold sites x {DEPTH} layers from the JAX checkpoint")
    for s, n in g.items():
        print(f"  {s:20s} w {n['w'].shape}  a {n['lora_a'].shape}  b {n['lora_b'].shape}")
    print()
    hdr = (f"{'defect':<24}{'A verdict':>11}{'A x tol':>12}{'B verdict':>11}{'B x tol':>14}"
           f"   {'A sites checked'}")
    print(hdr); print("-" * (len(hdr) + 4))
    res = {}
    for d in DEFECTS:
        dl = deltas(g, d)
        A, B = gate_a(g, dl), gate_b(g, dl)
        res[d] = {"gate_A": A, "gate_B": B}
        nchk = sum(r.get("checked", False) for r in A["per_site"])
        print(f"{d:<24}{A['verdict']:>11}{A['over_tol']:>12,.3g}"
              f"{B['verdict']:>11}{B['over_tol']:>14,.3g}   {nchk}/{len(SITES)}")
    print()
    caught_a = [d for d in DEFECTS[1:] if res[d]["gate_A"]["verdict"] == "ABORT"]
    caught_b = [d for d in DEFECTS[1:] if res[d]["gate_B"]["verdict"] == "ABORT"]
    print(f"  A catches {len(caught_a)}/{len(DEFECTS)-1}   missed: {[d for d in DEFECTS[1:] if d not in caught_a]}")
    print(f"  B catches {len(caught_b)}/{len(DEFECTS)-1}   missed: {[d for d in DEFECTS[1:] if d not in caught_b]}")
    print(f"  correct merge: A {res['0_correct']['gate_A']['verdict']}, "
          f"B {res['0_correct']['gate_B']['verdict']}  (negative control)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "tol": TOL, "depth": DEPTH, "scaling": SCALING,
        "checkpoint": str(CKPT),
        "gate_A": "kianhk6/IMLE-VLA openpi/scripts/merge_all_lora.py L68-87, "
                  "commit a6229cddb4a3887373deac9bb579506b0383c906",
        "gate_B": "ours: adapter-relative Frobenius, all layers, all sites",
        "sites": {k: v for k, v in SITES.items()},
        "gate_A_sites": sorted(GATE_A_SITES),
        "results": res,
        "summary": {"A_caught": caught_a, "B_caught": caught_b},
    }, indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
