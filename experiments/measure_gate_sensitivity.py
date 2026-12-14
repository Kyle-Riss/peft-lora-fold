"""Does `assert_merge_parity` actually separate the two fold rules, and by how much?

The gate pushes one random activation through the runtime adapter and through the merged
weight and refuses the conversion when they disagree by more than `tol`. Three things a
reviewer can reasonably ask about that, all answerable offline:

  A. How does the verdict depend on `tol`?  Sweep 1e-3 .. 1e-9 and report, per rule,
     the margin between the rule's error and the threshold.
  B. How does it depend on the probe input?  The gate draws ONE standard normal at
     B=T=2. If a different draw could make the defect look small, the gate is luck.
     Random draws answer this weakly; the exact worst case over ALL inputs answers it
     completely, and is cheap here because the derived delta has rank <= r.
  C. Would it have caught the bundle that actually shipped?  Run the real gate on the
     real adapters of E7 grounded v1 with the old rule patched back in.

Everything comes from artifacts already on disk. `xarm6_bundle_v1_fixed` is the runtime arm,
so it still carries `o_lora_a`/`o_lora_b` and an UNMERGED `o_proj` -- that is the base
weight and both adapter factors, which is all three fold rules need. `xarm6_bundle_v1` and
`xarm6_bundle_v1_merged` are the two merged bundles, so §0 can say which rule each one used
instead of trusting the manifest.

Bundles are BF16. That quantises the adapter values but not the agreement between the two
paths: both the runtime product and the merged weight are computed from the same upcast
floats, so the derived rule's residual is still float32 round-off, which is what the gate
sees in the real pipeline.
"""
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

import openpi.models.lora  # noqa: E402

BUNDLES = WORK
RUNTIME_ARM = BUNDLES / "xarm6_bundle_v1_fixed"      # adapters kept in the graph
SHIPPED = BUNDLES / "xarm6_bundle_v1"                # the bundle that actually shipped
REMADE = BUNDLES / "xarm6_bundle_v1_merged"          # manifest says head_summed
OUT = BUNDLES / "xarm6_gate_sensitivity.json"

EQN = "BTNH,NHD->BTD"          # attn_vec_einsum_1 -- the only site with an orphan axis
N_HEADS, HEAD_DIM, WIDTH = 8, 256, 1024
PREFIX = "paligemma_with_expert.gemma_expert.model.layers"


# ─────────────────────────────────────────────────────────── safetensors, header only

def _open(path: Path):
    f = (path / "model.safetensors").open("rb")
    n = struct.unpack("<Q", f.read(8))[0]
    head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    return f, head, 8 + n


def _read(f, head, off, key) -> np.ndarray:
    spec = head[key]
    start, end = spec["data_offsets"]
    f.seek(off + start)
    raw = f.read(end - start)
    if spec["dtype"] == "BF16":
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        arr = u.view(np.float32)
    elif spec["dtype"] in ("F32", "F64"):
        arr = np.frombuffer(raw, dtype="<f4" if spec["dtype"] == "F32" else "<f8").astype(np.float32)
    else:
        raise ValueError(f"{key}: unexpected dtype {spec['dtype']}")
    return arr.reshape(spec["shape"])


def _o_proj_to_jax(pt: np.ndarray) -> np.ndarray:
    """Invert the converter's reshape: jax [N,H,D] -> pt [D, N*H].

    `convert_jax_model_to_pytorch.py:327` writes
        w[i].reshape(N*H, D).transpose(1, 0)
    so the inverse is a transpose and a reshape, in that order.
    """
    return pt.T.reshape(N_HEADS, HEAD_DIM, WIDTH)


def load_layers():
    """Per layer: base weight, both adapter factors, and both shipped merged weights."""
    f_rt, h_rt, o_rt = _open(RUNTIME_ARM)
    f_sh, h_sh, o_sh = _open(SHIPPED)
    f_rm, h_rm, o_rm = _open(REMADE)

    depth = 1 + max(
        int(m.group(1))
        for k in h_rt
        if (m := re.match(rf"{re.escape(PREFIX)}\.(\d+)\.self_attn\.o_lora_a$", k))
    )
    out = []
    for i in range(depth):
        base = f"{PREFIX}.{i}.self_attn"
        out.append({
            "layer": i,
            "w": _o_proj_to_jax(_read(f_rt, h_rt, o_rt, f"{base}.o_proj.weight")),
            "a": _read(f_rt, h_rt, o_rt, f"{base}.o_lora_a"),      # [N, H, L]
            "b": _read(f_rt, h_rt, o_rt, f"{base}.o_lora_b"),      # [N, L, D]
            "w_shipped": _o_proj_to_jax(_read(f_sh, h_sh, o_sh, f"{base}.o_proj.weight")),
            "w_remade": _o_proj_to_jax(_read(f_rm, h_rm, o_rm, f"{base}.o_proj.weight")),
        })
    return out, depth


# ─────────────────────────────────────────────────────────────────── the two fold rules

def delta_derived(a: np.ndarray, b: np.ndarray, scaling: float = 1.0) -> np.ndarray:
    """Sum B over the orphan axis first, then fold. This is what `fold_delta` derives."""
    return scaling * np.einsum("NHL,LD->NHD", a, b.sum(axis=0))


def delta_ordinary(a: np.ndarray, b: np.ndarray, scaling: float = 1.0) -> np.ndarray:
    """W + A@B, per head. The rule the first converter used, and the defect."""
    return scaling * np.einsum("NHL,NLD->NHD", a, b)


def runtime_out(x: np.ndarray, a: np.ndarray, b: np.ndarray, scaling: float = 1.0) -> np.ndarray:
    """What JAX runs: two einsums, the second one summing the orphan axis away."""
    eqn_a, eqn_b = openpi.models.lora.make_lora_eqns(EQN)
    return scaling * np.einsum(eqn_b, np.einsum(eqn_a, x, a), b)


def rel(ref: np.ndarray, got: np.ndarray) -> float:
    return float(np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-30))


# ─────────────────────────────────────────────────── §0 which rule did each bundle use?

def identify(layers) -> dict:
    """Name the shipped bundles by the rule their weights match, not by their manifest."""
    rows = []
    for L in layers:
        d_der, d_ord = delta_derived(L["a"], L["b"]), delta_ordinary(L["a"], L["b"])
        shipped_delta = L["w_shipped"] - L["w"]
        remade_delta = L["w_remade"] - L["w"]
        rows.append({
            "layer": L["layer"],
            "shipped_vs_ordinary": rel(d_ord, shipped_delta),
            "shipped_vs_derived": rel(d_der, shipped_delta),
            "remade_vs_ordinary": rel(d_ord, remade_delta),
            "remade_vs_derived": rel(d_der, remade_delta),
        })
    agg = {k: float(np.median([r[k] for r in rows])) for k in rows[0] if k != "layer"}
    return {"per_layer": rows, "median": agg}


# ───────────────────────────────────────────────────────────── §A tolerance sweep

def sweep(layers, tols, rng_seed: int = 0) -> dict:
    """Per-layer error of each rule under the gate's own probe, then pass/fail per tol."""
    rng = np.random.RandomState(rng_seed)
    per_layer = []
    for L in layers:
        a, b = L["a"], L["b"]
        x = rng.standard_normal((2, 2, N_HEADS, HEAD_DIM)).astype(np.float32)  # gate uses B=T=2
        ref = runtime_out(x, a, b)
        e_der = rel(ref, np.einsum(EQN, x, delta_derived(a, b)))
        e_ord = rel(ref, np.einsum(EQN, x, delta_ordinary(a, b)))
        per_layer.append({"layer": L["layer"], "derived": e_der, "ordinary": e_ord})

    worst_der = max(r["derived"] for r in per_layer)
    best_ord = min(r["ordinary"] for r in per_layer)     # the defect's easiest layer
    table = []
    for t in tols:
        table.append({
            "tol": t,
            "derived_passes": bool(worst_der <= t),
            "ordinary_passes": bool(best_ord <= t),
            "derived_headroom": float(t / worst_der) if worst_der else float("inf"),
            "ordinary_exceeds_by": float(best_ord / t),
        })
    return {
        "per_layer": per_layer,
        "worst_derived": worst_der,
        "best_case_ordinary": best_ord,
        "separation": float(best_ord / worst_der),
        "table": table,
    }


# ─────────────────────────────────────────────── §B does the probe input matter?

def random_probes(layers, n_draws: int = 200) -> dict:
    """Vary seed, token count and distribution. Report the extremes, not the mean."""
    shapes = [(1, 1), (2, 2), (1, 16), (8, 48)]
    dists = {
        "normal": lambda r, s: r.standard_normal(s),
        "uniform": lambda r, s: r.uniform(-1, 1, s),
        "heavy_tail": lambda r, s: r.standard_cauchy(s),
        "sparse_1pct": lambda r, s: r.standard_normal(s) * (r.uniform(size=s) < 0.01),
        "one_head": lambda r, s: r.standard_normal(s) * _head_mask(s, 0),
        "big_scale": lambda r, s: r.standard_normal(s) * 1e4,
        "small_scale": lambda r, s: r.standard_normal(s) * 1e-4,
    }
    rows = {}
    for name, fn in dists.items():
        e_ord, e_der = [], []
        for d in range(n_draws):
            r = np.random.RandomState(1000 + d)
            L = layers[d % len(layers)]
            bt = shapes[d % len(shapes)]
            x = np.ascontiguousarray(fn(r, (*bt, N_HEADS, HEAD_DIM)), dtype=np.float32)
            if not np.isfinite(x).all() or np.linalg.norm(x) == 0:
                continue
            ref = runtime_out(x, L["a"], L["b"])
            if np.linalg.norm(ref) == 0:
                continue
            e_ord.append(rel(ref, np.einsum(EQN, x, delta_ordinary(L["a"], L["b"]))))
            e_der.append(rel(ref, np.einsum(EQN, x, delta_derived(L["a"], L["b"]))))
        rows[name] = {
            "n": len(e_ord),
            "ordinary_min": float(np.min(e_ord)), "ordinary_med": float(np.median(e_ord)),
            "ordinary_max": float(np.max(e_ord)),
            "derived_max": float(np.max(e_der)),
        }
    return rows


def _head_mask(shape, head):
    m = np.zeros(shape, dtype=np.float32)
    m[..., head, :] = 1.0
    return m


def worst_case_input(layers, probe_layers=(0, 9, 17)) -> dict:
    """The exact infimum of the ordinary rule's relative error over ALL inputs.

    Two wrong answers preceded this one, and both are worth stating because the fix is
    the same idea each time: the orphan axis couples things that look independent.

      1. Minimising only over the derived delta's row space. Wrong -- a component in
         null(R) costs nothing in the denominator but can cancel part of the numerator.
      2. Concluding from rank counting that some u has Eu = 0 while Ru != 0, which would
         make the infimum 0. Wrong, and the numbers said so: at the u it produced the
         DERIVED rule's error blew up too, which cannot happen for an identity -- the
         denominator had gone to zero, so u was in null(R) as well.

    The reason is structural. Write a_n for A[n] and b_n for B[n]. Every column of the
    ordinary delta is  vstack_n(a_n c_n)  for some c_n, and so is every column of the
    derived delta (with c_n = sum_n' b_n' the same for all n). Both therefore live in

        S = { vstack_n (a_n c_n) : c_n in R^L },   dim S <= N*L = 128,

    and E = Q - R spans S as well, so rowspace(R) is contained in rowspace(E) and
    null(E) is contained in null(R). No input can zero the numerator while keeping the
    denominator alive. The infimum is positive, and this computes it:

        u = V_r z + Z w,  V_r spanning rowspace(R), Z spanning null(R) (so R Z = 0)
        ||Ru|| = ||R V_r z||,   min over w of ||Eu|| = ||Pi E V_r z||

    with Pi projecting off range(E Z). Substituting y = R V_r z and restricting y to
    range(R V_r) leaves an r-column matrix whose smallest singular value is the answer.
    `check_rel` rebuilds the minimising input and measures it, so the bound is verified
    rather than asserted.
    """
    rows = []
    for i in probe_layers:
        L = layers[i]
        a, b = L["a"], L["b"]
        n_h = N_HEADS * HEAD_DIM
        R = delta_derived(a, b).reshape(n_h, WIDTH).T.astype(np.float64)
        Q = delta_ordinary(a, b).reshape(n_h, WIDTH).T.astype(np.float64)
        E = Q - R

        _, s_r, vt_r = np.linalg.svd(R, full_matrices=True)
        r = int((s_r > s_r.max() * 1e-8).sum())
        V_r, Z = vt_r[:r].T, vt_r[r:].T

        # is rowspace(R) really inside rowspace(E)? principal angles say so or not.
        u_e, s_e, _ = np.linalg.svd(E, full_matrices=False)
        rank_e = int((s_e > s_e.max() * 1e-8).sum())
        basis_e = u_e[:, :rank_e]
        _, s_q, vt_q = np.linalg.svd(E, full_matrices=True)
        row_e = vt_q[:rank_e].T
        cos_angles = np.linalg.svd(row_e.T @ V_r, compute_uv=False)
        containment = float(cos_angles.min())      # 1.0 => rowspace(R) inside rowspace(E)

        EZ = E @ Z
        u_z, s_z, _ = np.linalg.svd(EZ, full_matrices=False)
        keep_z = s_z > max(s_z.max(), 1e-300) * 1e-8
        bz = u_z[:, keep_z]
        G = E @ V_r - bz @ (bz.T @ (E @ V_r))       # Pi E V_r
        Rv = R @ V_r
        q_y, _ = np.linalg.qr(Rv)
        M = G @ np.linalg.pinv(Rv) @ q_y
        sv = np.linalg.svd(M, compute_uv=False)
        inf = float(sv.min())

        # rebuild the minimiser and measure it, as a check on the algebra
        _, _, vt_m = np.linalg.svd(M, full_matrices=False)
        t = vt_m[-1]
        z = np.linalg.pinv(Rv) @ (q_y @ t)
        w = -np.linalg.lstsq(E @ Z, E @ V_r @ z, rcond=None)[0]
        u = V_r @ z + Z @ w
        u = u / np.linalg.norm(u)
        x = u.reshape(1, 1, N_HEADS, HEAD_DIM).astype(np.float32)
        ref = runtime_out(x, a, b)
        rows.append({
            "layer": i,
            "rank_derived": r, "rank_error_map": rank_e,
            "rowspace_containment_cos": containment,
            "ordinary_rel_inf": inf,
            "check_rel_at_minimiser": rel(ref, np.einsum(EQN, x, delta_ordinary(a, b))),
            "check_derived_rel_there": rel(ref, np.einsum(EQN, x, delta_derived(a, b))),
        })
    return {
        "per_layer": rows,
        "global_inf": float(min(r["ordinary_rel_inf"] for r in rows)),
    }


def left_tail(layers, n_draws: int = 20000) -> dict:
    """How close does a DRAWN probe ever get to the tolerance? Empirical left tail."""
    vals = []
    for d in range(n_draws):
        r = np.random.RandomState(50_000 + d)
        L = layers[d % len(layers)]
        x = r.standard_normal((1, 1, N_HEADS, HEAD_DIM)).astype(np.float32)
        ref = runtime_out(x, L["a"], L["b"])
        vals.append(rel(ref, np.einsum(EQN, x, delta_ordinary(L["a"], L["b"]))))
    v = np.array(vals)
    return {
        "n": int(v.size),
        "min": float(v.min()),
        "q001": float(np.quantile(v, 0.001)),
        "q01": float(np.quantile(v, 0.01)),
        "median": float(np.median(v)),
        "max": float(v.max()),
    }


# ───────────────────────────────────────────── §C run the real gate on the real adapters

def run_real_gate(layers, depth, tol: float = 1e-5) -> dict:
    """Call `assert_merge_parity` itself, once per rule, on stacked real parameters."""
    import importlib

    conv = importlib.import_module("convert_jax_to_pytorch_lora_merged")
    key = "llm/layers/attn/attn_vec_einsum_1"
    params = {
        f"{key}/w": np.stack([L["w"] for L in layers]),
        f"{key}/lora_a": np.stack([L["a"] for L in layers]),
        f"{key}/lora_b": np.stack([L["b"] for L in layers]),
    }
    out = {}
    for rule in ("derived", "ordinary"):
        original = conv.fold_delta
        if rule == "ordinary":
            # Reinstate the pre-fix rule: pair each head's A with its own B.
            def ordinary_fold(eqn, A, B, scaling=1.0, axes=(-2, -1)):
                return scaling * np.einsum("...NHL,...NLD->...NHD", A, B)

            conv.fold_delta = ordinary_fold
        try:
            conv.assert_merge_parity(params, scaling=1.0, tol=tol)
            out[rule] = {"blocked": False, "message": None}
        except RuntimeError as exc:
            first = str(exc).strip().splitlines()[0]
            err = re.search(r"rel error\s+([0-9.eE+-]+)", str(exc))
            out[rule] = {
                "blocked": True,
                "message": first,
                "rel_error": float(err.group(1)) if err else None,
            }
        finally:
            conv.fold_delta = original
    out["depth_stacked"] = depth
    out["tol"] = tol
    return out


# ──────────────────────────────────────────────────────────────────────────── report

def main() -> None:
    layers, depth = load_layers()
    print(f"E7 grounded v1 -- attn_vec_einsum_1, {depth} layers, "
          f"N={N_HEADS} H={HEAD_DIM} D={WIDTH}, rank L={layers[0]['a'].shape[-1]}\n")

    ident = identify(layers)
    print("§0  어느 번들이 어느 규칙을 썼나 (manifest 말고 가중치로)")
    m = ident["median"]
    print(f"    xarm6_bundle_v1 (출하본)   vs ordinary {m['shipped_vs_ordinary']:.2e}   "
          f"vs derived {m['shipped_vs_derived']:.2e}")
    print(f"    xarm6_bundle_v1_merged     vs ordinary {m['remade_vs_ordinary']:.2e}   "
          f"vs derived {m['remade_vs_derived']:.2e}")
    print(f"    → 출하본 = {'ordinary (결함)' if m['shipped_vs_ordinary'] < m['shipped_vs_derived'] else 'derived'}"
          f" / 재제작본 = {'derived' if m['remade_vs_derived'] < m['remade_vs_ordinary'] else 'ordinary'}\n")

    tols = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]
    sw = sweep(layers, tols)
    print("§A  threshold 민감도   (게이트 자신의 탐침: standard normal, B=T=2)")
    print(f"    derived 최악  {sw['worst_derived']:.3e}      ordinary 최선  {sw['best_case_ordinary']:.3e}"
          f"      분리비 {sw['separation']:.3g}×\n")
    print(f"    {'tol':>8}  {'derived':>9}  {'ordinary':>9}   {'derived 여유':>13}  {'ordinary 초과':>13}")
    for row in sw["table"]:
        print(f"    {row['tol']:>8.0e}  {'통과' if row['derived_passes'] else '🔴 차단':>9}  "
              f"{'통과' if row['ordinary_passes'] else '차단':>9}   "
              f"{row['derived_headroom']:>12.1f}×  {row['ordinary_exceeds_by']:>12.3g}×")
    print()

    rp = random_probes(layers)
    print("§B-1  입력 분포를 바꿔도  (200 draw × 4 토큰수, 층을 돌려가며)")
    print(f"    {'분포':<14} {'n':>4}  {'ordinary 최소':>13} {'중앙':>10} {'최대':>10}  {'derived 최대':>12}")
    for name, r in rp.items():
        print(f"    {name:<14} {r['n']:>4}  {r['ordinary_min']:>13.4f} {r['ordinary_med']:>10.4f} "
              f"{r['ordinary_max']:>10.4f}  {r['derived_max']:>12.2e}")
    print()

    adv = worst_case_input(layers)
    print("§B-2  모든 입력에 대한 정확한 하한 (표본이 아니라 하한, 그리고 검산까지)")
    print(f"    {'층':>4}  {'rank R':>7} {'rank E':>7} {'포함 cos':>9}"
          f"  {'하한':>10}  {'검산 ordinary':>14}  {'검산 derived':>13}")
    for r in adv["per_layer"]:
        print(f"    {r['layer']:>4}  {r['rank_derived']:>7} {r['rank_error_map']:>7} "
              f"{r['rowspace_containment_cos']:>9.6f}  {r['ordinary_rel_inf']:>10.4f}"
              f"  {r['check_rel_at_minimiser']:>14.4f}  {r['check_derived_rel_there']:>13.2e}")
    print(f"    → 어떤 입력을 넣어도 ordinary 오차는 {adv['global_inf']:.4f} 아래로 안 내려간다"
          f" = tol 1e-5 의 {adv['global_inf']/1e-5:.1e}배\n")

    tail = left_tail(layers)
    print(f"§B-3  뽑은 탐침의 좌측 꼬리 (표준정규 {tail['n']:,} draw, 1 토큰)")
    print(f"    최소 {tail['min']:.4f}   0.1%분위 {tail['q001']:.4f}   1%분위 {tail['q01']:.4f}"
          f"   중앙 {tail['median']:.4f}   최대 {tail['max']:.4f}")
    print(f"    → 최소값조차 tol=1e-5 의 {tail['min']/1e-5:.2g}배\n")

    gate = run_real_gate(layers, depth)
    print("§C  실제 게이트 호출 (examples/convert_jax_to_pytorch_lora_merged.assert_merge_parity)")
    for rule in ("derived", "ordinary"):
        g = gate[rule]
        verdict = "🔴 CONVERSION ABORTED" if g["blocked"] else "✅ 통과"
        extra = f"  rel={g['rel_error']:.3e}" if g.get("rel_error") else ""
        print(f"    {rule:<9} {verdict}{extra}")
    print()

    payload = {
        "subject": "E7 grounded v1 / attn_vec_einsum_1",
        "depth": depth, "n_heads": N_HEADS, "head_dim": HEAD_DIM, "width": WIDTH,
        "identify": ident, "sweep": sw, "random_probes": rp,
        "adversarial": adv, "left_tail": tail, "real_gate": gate,
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
