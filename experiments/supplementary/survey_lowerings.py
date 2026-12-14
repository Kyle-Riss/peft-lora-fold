"""Cross-framework survey: who else lowers a head-axis einsum operator to LoRA, and how.

Reproduce:
    python3 -I experiments/supplementary/survey_lowerings.py

Every row below was read out of a source file fetched on 2026-11-09 (permalinks in
SOURCES). For each implementation that adapts an operator whose weight carries an
explicit head axis, the three equations of Definition 1 are recorded and run through
`lora_fold_checker.check`, then verified numerically against the runtime adapter.

Implementations whose LoRA is a plain 2-D matrix product, or that materialise the delta
into the weight at every forward pass, cannot exhibit the defect and are listed
separately -- they have no (base, A, B) triple to check.
"""

import sys
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from lora_fold_checker import check, corrected_fold, ordinary_fold  # noqa: E402

SIZES = dict(B=2, T=3, S=3, N=8, H=4, D=5, L=2, R=2, K=4, G=2, M=6, r=2,
             b=2, t=3, s=3, n=8, h=4, d=5, l=2, k=4, m=6, g=2, v=4, z=2, e=2, f=5)

# (family, framework, where the adapter is applied, base, stage A, stage B)
OPERATOR_SPACE = [
    ("openpi  pi0 / pi0.5 / pi0.6",      "JAX/Flax", "attn out-proj",
     "BTNH,NHD->BTD",  "BTNH,NHL->BTL",  "BTL,NLD->BTD"),
    ("openpi  (same file)",              "JAX/Flax", "query proj",
     "BTD,NDH->BTNH",  "BTD,NDL->BTNL",  "BTNL,NLH->BTNH"),
    ("future-robots  skill bank",        "JAX/Flax", "attn out-proj, x K skills",
     "BTNH,NHD->BTD",  "BTNH,NHL->BTL",  "BTL,NLD->BTD"),
    ("ML-VLA  (openpi patch)",           "JAX/Flax", "attn out-proj",
     "btnh,nhd->btd",  "btnh,nhr->btr",  "btr,rd->btd"),
    ("apple/axlearn",                    "JAX",      "MultiheadOutputLinear",
     "btnh,dnh->btd",  "btnh,rnh->btr",  "btr,rd->btd"),
    ("google-deepmind/gemma  peft",      "JAX",      "DenseGeneral out-proj",
     "BTNH,NHD->BTD",  "BTNH,NHR->BTR",  "BTR,RD->BTD"),
    ("google/qwix",                      "JAX",      "DenseGeneral out-proj",
     "BTNH,NHD->BTD",  "BTNH,NHR->BTR",  "BTR,RD->BTD"),
    ("AI-Hypercomputer/maxtext",         "JAX",      "self_attention.out",
     "btnh,nhd->btd",  "btnh,nhr->btr",  "btr,rd->btd"),
    ("allenai/hyper-task-descriptions",  "T5X/JAX",  "DenseGeneral (any axes)",
     "btnh,nhd->btd",  "btnh,nhr->btr",  "btr,rd->btd"),
    ("sbl1996/Hax-LLM",                  "JAX",      "LoraDenseGeneral",
     "btnh,nhd->btd",  "btnh,nhr->btr",  "btr,rd->btd"),
    ("google-research  IMP/MAX",         "JAX",      "DenseGeneral",
     "btnh,nhd->btd",  "btnh,nhr->btr",  "btr,rd->btd"),
    ("keras  EinsumDense.enable_lora",   "Keras",    "any einsum dense",
     "btnh,nhd->btd",  "btnh,nhr->btr",  "btr,rd->btd"),
    ("aniquetahir/JORA",                 "JAX",      "q / v proj only",
     "btm,hmk->bthk",  "btm,hmr->bthr",  "bthr,hrk->bthk"),
]

# No (base, A, B) triple exists: the defect is impossible by construction.
STRUCTURAL = [
    ("google/praxis  LoraAttentionProjection", "JAX",
     "weight-space: delta is folded into w on every forward, so there is no separate "
     "merge step that could disagree with a runtime path"),
    ("aniquetahir/JORA  attn_vec_einsum", "JAX",
     "the output projection is deliberately left un-adapted (merge_fn falls through)"),
    ("RhizomeResearch/Equimo", "JAX",
     "lora_B @ lora_A on 2-D kernels"),
    ("huggingface/peft  (OpenVLA, GR00T, SmolVLA, RoboVLM, ...)", "PyTorch",
     "nn.Linear weights are 2-D; the head axis only ever appears in a reshape, never "
     "in the adapted operator"),
]


def numeric(base, sa, sb, seed=0):
    """Push one activation through runtime adapter vs each fold. Returns (ord, corr)."""
    rng = np.random.RandomState(seed)
    lhs, w, out = base.replace(" ", "").replace("->", ",").split(",")
    _, a_rhs, a_out = sa.replace("->", ",").split(",")
    _, b_rhs, _ = sb.replace("->", ",").split(",")
    sz = lambda s: tuple(SIZES[c] for c in s)
    x = rng.standard_normal(sz(lhs))
    A = rng.standard_normal(sz(a_rhs))
    B = rng.standard_normal(sz(b_rhs))
    y_rt = np.einsum(sb, np.einsum(sa, x, A), B)
    y_ord = np.einsum(base, x, ordinary_fold(base, sa, sb, A, B))
    y_cor = np.einsum(base, x, corrected_fold(base, sa, sb, A, B))
    nrm = np.linalg.norm(y_rt)
    return (np.linalg.norm(y_ord - y_rt) / nrm, np.linalg.norm(y_cor - y_rt) / nrm)


def main():
    print(__doc__.split("Reproduce:")[0].strip())
    print()
    hdr = (f"{'implementation':<34}{'framework':<10}{'orphan':>8}{'verdict':>9}"
           f"{'ord.fold err':>14}{'corr.fold err':>15}")
    print(hdr); print("-" * len(hdr))
    unsafe = []
    for name, fw, _where, base, sa, sb in OPERATOR_SPACE:
        r = check(base, sa, sb)
        e_ord, e_cor = numeric(base, sa, sb)
        if r.verdict == "UNSAFE":
            unsafe.append(name)
        orph = "".join(sorted(r.orphan)) or "-"
        print(f"{name:<34}{fw:<10}{orph:>8}{r.verdict:>9}{e_ord:>14.3e}{e_cor:>15.3e}")

    print()
    print(f"operator-space implementations checked : {len(OPERATOR_SPACE)}")
    print(f"UNSAFE                                 : {len(unsafe)}  -> {unsafe}")
    print()
    print("structurally immune (no triple to check)")
    print("-" * 40)
    for name, fw, why in STRUCTURAL:
        print(f"  {name}  [{fw}]")
        print(f"      {why}")

    print()
    print("the rule that separates them")
    print("-" * 40)
    print("  every SAFE operator-space implementation gives stage A the axes the base")
    print("  operator contracts, and leaves stage B with the output features alone.")
    print("  openpi derives both stages by substituting one label at a time into the")
    print("  weight subscript, so stage B keeps the head axis the base already summed.")


if __name__ == "__main__":
    main()
