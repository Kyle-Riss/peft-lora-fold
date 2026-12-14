"""Do the community merge tools pass our gate, and does the gate catch defects the checker cannot?

Two experiments on the real trained adapters of E7 grounded v1, both offline.

  (2) Community-fix audit. Three public tools fix the orphan axis independently of us:
      tqb-web/openpi-lora-merge, kianhk6/IMLE-VLA, luo-jingw/VLA_AGENT. Their fold rules
      are reimplemented here verbatim from their sources (cited per rule) and pushed
      through `assert_merge_parity`. Registered before running: all three passing is a
      negative control for the gate; any one failing is evidence that per-operator fixes
      are partial. Both outcomes are reported.

  (3) Mutation test. Five defects injected into a correct merge. For each, the static
      criterion's verdict (what the checker can see from the equations) is reported
      beside the gate's verdict (what the runtime probe sees). The criterion is expected
      to see exactly one of the five; the gate is expected to see all five. That gap is
      the argument for keeping both.

Reads only `xarm6_bundle_v1_fixed`, which is the runtime arm and therefore still carries the
unmerged base weight and both adapter factors. numpy only, no GPU, no JAX.
"""
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
pass  # supplementary/ is on sys.path via _paths

import lora_fold_checker as checker  # noqa: E402
import openpi.models.lora as oplora  # noqa: E402

RUNTIME_ARM = (WORK / "xarm6_bundle_v1_fixed")
OUT = (WORK / "xarm6_community_merge_audit.json")

EQN = "BTNH,NHD->BTD"
N_HEADS, HEAD_DIM, WIDTH = 8, 256, 1024
RANK, ALPHA = 16, 16.0
SCALING = ALPHA / RANK                       # gemma.py:102 -- LoRAConfig(rank=16, alpha=16.0)
PREFIX = "paligemma_with_expert.gemma_expert.model.layers"

GATE_TOL = 1e-5                              # converter default
GATE_SEED = 0                                # assert_merge_parity uses RandomState(0), B=T=2


# ───────────────────────────────────────────────────────────────── safetensors reading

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
        arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    elif spec["dtype"] == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    else:
        raise ValueError(f"{key}: unexpected dtype {spec['dtype']}")
    return arr.reshape(spec["shape"])


def _o_proj_to_jax(pt: np.ndarray) -> np.ndarray:
    """convert_jax_model_to_pytorch.py:327 writes w.reshape(N*H, D).T -- invert it."""
    return pt.T.reshape(N_HEADS, HEAD_DIM, WIDTH)


def load_layers():
    f, h, off = _open(RUNTIME_ARM)
    depth = 1 + max(
        int(m.group(1))
        for k in h
        if (m := re.match(rf"{re.escape(PREFIX)}\.(\d+)\.self_attn\.o_lora_a$", k))
    )
    layers = []
    for i in range(depth):
        base = f"{PREFIX}.{i}.self_attn"
        layers.append({
            "layer": i,
            "w": _o_proj_to_jax(_read(f, h, off, f"{base}.o_proj.weight")),  # [N,H,D]
            "a": _read(f, h, off, f"{base}.o_lora_a"),                      # [N,H,L]
            "b": _read(f, h, off, f"{base}.o_lora_b"),                      # [N,L,D]
        })
    return layers, depth


# ──────────────────────────────────────────────────────────── the fold rules, as written

def rule_ours(a, b):
    """Our exporter: sum B over the orphan axis, then fold."""
    return SCALING * np.einsum("NHL,LD->NHD", a, b.sum(axis=0))


def rule_ordinary(a, b):
    """W + A@B per head. The rule the first bundle shipped."""
    return SCALING * np.einsum("NHL,NLD->NHD", a, b)


def rule_tqb(a, b):
    """tqb-web/openpi-lora-merge merge_lora.py:98

        delta = np.einsum("lnhr,lrd->lnhd", lora_a, np.sum(lora_b, axis=1))
        state_dict[base_key] = base + delta * scale        # scale = alpha / rank

    Their arrays carry a leading layer axis; one layer here, so "l" drops out and the
    sum over their axis=1 is the sum over N.
    """
    return np.einsum("nhr,rd->nhd", a, np.sum(b, axis=0)) * SCALING


def rule_imle(a, b):
    """kianhk6/IMLE-VLA openpi/scripts/merge_all_lora.py:65

        b32 = jnp.broadcast_to(jnp.sum(b32, axis=1, keepdims=True), b32.shape)
        delta = jnp.einsum("...ir,...ro->...io", a32, b32) * SCALING

    Broadcasting the summed B back over N and then contracting per head is the same
    value as contracting once against the sum; reproduced as written rather than
    simplified, so that a divergence would show up.
    """
    b_sum = np.broadcast_to(np.sum(b, axis=0, keepdims=True), b.shape)
    return np.einsum("nir,nro->nio", a, b_sum) * SCALING


def rule_vla_agent(a, b):
    """luo-jingw/VLA_AGENT lora_merge.py:54-65 -- derived from the equation, not hardcoded.

    Relabels any B index that appears in neither the stage-1 output nor the base output
    to a fresh letter, so einsum contracts it. For BTNH,NHD->BTD that fresh letter is N.
    """
    lhs, rhs, out = re.match("(.*),(.*)->(.*)", EQN).groups()
    a_label, b_label = rhs[-2], rhs[-1]
    a_rhs, a_out = rhs.replace(b_label, "L"), out.replace(b_label, "L")
    b_rhs = rhs.replace(a_label, "L")
    fresh = iter("UVWXY")
    b_rhs = "".join(c if (c in a_out or c in out) else next(fresh) for c in b_rhs)
    return SCALING * np.einsum(f"{a_rhs},{b_rhs}->{rhs}", a, b)


COMMUNITY = {
    "ours (exporter)": rule_ours,
    "tqb-web/openpi-lora-merge": rule_tqb,
    "kianhk6/IMLE-VLA": rule_imle,
    "luo-jingw/VLA_AGENT": rule_vla_agent,
    "ordinary per-head (shipped)": rule_ordinary,
}


# ───────────────────────────────────────────────────────────────────────── the gate

def runtime_out(x, a, b):
    """What JAX runs: the two derived einsums, the second summing the orphan axis away."""
    eqn_a, eqn_b = oplora.make_lora_eqns(EQN)
    return SCALING * np.einsum(eqn_b, np.einsum(eqn_a, x, a), b)


def rel(ref, got):
    return float(np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-30))


def gate(layers, delta_fn, probe_layers=None, tol=GATE_TOL):
    """assert_merge_parity: one RandomState(0) activation at B=T=2, on three probe layers."""
    depth = len(layers)
    probe_layers = probe_layers if probe_layers is not None else [0, depth // 2, depth - 1]
    rng = np.random.RandomState(GATE_SEED)
    errs = []
    for i in probe_layers:
        L = layers[i]
        x = rng.standard_normal((2, 2, N_HEADS, HEAD_DIM)).astype(np.float32)
        ref = runtime_out(x, L["a"], L["b"])
        got = np.einsum(EQN, x, delta_fn(L["a"], L["b"]))
        errs.append({"layer": i, "rel": rel(ref, got)})
    worst = max(e["rel"] for e in errs)
    return {"per_probe": errs, "worst_rel": worst, "tol": tol, "passes": bool(worst <= tol)}


# ──────────────────────────────────────────────── (3) mutations of a correct merge

def mut_adapter_dropped(a, b):
    """The failure mode of all ten public conversion scripts: no merge step at all."""
    return np.zeros((N_HEADS, HEAD_DIM, WIDTH), dtype=np.float32)


def mut_orphan_per_head(a, b):
    """The defect this paper is about."""
    return rule_ordinary(a, b)


def mut_rslora_scale(a, b):
    """alpha/sqrt(rank) instead of alpha/rank -- a plausible misreading of the config."""
    return (ALPHA / np.sqrt(RANK)) * np.einsum("NHL,LD->NHD", a, b.sum(axis=0))


def mut_bf16_storage(a, b):
    """Merged weights stored in bfloat16. openpi issue #958 reports this as a real drift."""
    d = rule_ours(a, b)
    u = d.view(np.uint32) if d.dtype == np.float32 else d.astype(np.float32).view(np.uint32)
    return ((u & np.uint32(0xFFFF0000))).view(np.float32).astype(np.float32)


def mut_head_transpose(a, b):
    """Head layout permuted on the way out -- the reshape/transpose order got swapped."""
    d = rule_ours(a, b)
    return np.ascontiguousarray(d[::-1])


MUTATIONS = {
    "adapter dropped":        (mut_adapter_dropped, "no"),
    "orphan-axis per-head":   (mut_orphan_per_head, "YES"),
    "alpha/sqrt(rank) scale": (mut_rslora_scale, "no"),
    "bf16 merged storage":    (mut_bf16_storage, "no"),
    "head layout permuted":   (mut_head_transpose, "no"),
}


def main():
    layers, depth = load_layers()
    print(f"E7 grounded v1 runtime arm: {depth} expert layers, "
          f"N={N_HEADS} H={HEAD_DIM} D={WIDTH} rank={RANK} scaling={SCALING:g}\n")

    # What the static criterion sees, once, from the equations alone.
    eqn_a, eqn_b = oplora.make_lora_eqns(EQN)
    r = checker.check(EQN, eqn_a, eqn_b)
    print(f"checker({EQN}) -> orphan={sorted(r.orphan)} verdict={r.verdict}\n")

    print("=" * 78)
    print("(2) community fixes through assert_merge_parity   tol=1e-5, probes [0, 9, 17]")
    print("=" * 78)
    print(f"{'merge rule':<30}{'worst rel err':>16}{'margin vs tol':>16}{'gate':>10}")
    audit = {}
    for name, fn in COMMUNITY.items():
        g = gate(layers, fn)
        margin = g["worst_rel"] / GATE_TOL
        print(f"{name:<30}{g['worst_rel']:>16.3e}{margin:>15.2e}x"
              f"{('PASS' if g['passes'] else 'ABORT'):>10}")
        audit[name] = g

    # Do the three community rules agree with ours to the bit, across every layer?
    print(f"\n{'rule':<30}{'max |delta - ours| over all 18 layers':>42}")
    agree = {}
    for name, fn in COMMUNITY.items():
        m = max(float(np.max(np.abs(fn(L["a"], L["b"]) - rule_ours(L["a"], L["b"]))))
                for L in layers)
        print(f"{name:<30}{m:>42.3e}")
        agree[name] = m

    print("\n" + "=" * 78)
    print("(3) mutation test: static criterion vs runtime gate")
    print("=" * 78)
    print(f"{'injected defect':<26}{'criterion sees':>16}{'worst rel err':>16}{'gate':>10}")
    muts = {}
    for name, (fn, visible) in MUTATIONS.items():
        g = gate(layers, fn)
        print(f"{name:<26}{visible:>16}{g['worst_rel']:>16.3e}"
              f"{('PASS' if g['passes'] else 'ABORT'):>10}")
        muts[name] = {**g, "criterion_sees": visible}

    caught = sum(1 for m in muts.values() if not m["passes"])
    seen = sum(1 for m in muts.values() if m["criterion_sees"] == "YES")
    print(f"\ncriterion catches {seen}/{len(MUTATIONS)}   gate catches {caught}/{len(MUTATIONS)}")

    OUT.write_text(json.dumps(
        {"depth": depth, "scaling": SCALING, "tol": GATE_TOL,
         "checker": {"orphan": sorted(r.orphan), "verdict": r.verdict},
         "community_audit": audit, "max_abs_diff_vs_ours": agree, "mutations": muts},
        indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
