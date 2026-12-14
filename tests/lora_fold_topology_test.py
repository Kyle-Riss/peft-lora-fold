"""Does the rule hold for reduction structures openpi does not contain?

The 2160-case sweep varied rank, heads, dimensions, scaling and dtype, but only one of
its equations has an orphan axis at all. A reviewer reads that as one special case
wrapped in a parser, and they are right to: nothing there distinguishes a structural
rule from a fitted one.

So build the structures instead. An extra weight label becomes an orphan exactly when
the base equation contracts it -- present on the left, absent from the output -- because
the first LoRA einsum then consumes it and the second is left summing it away. That
condition says how to make more: contract two extra labels, or none, or one that the
input does not even carry, and put the LoRA axes somewhere other than the last two.

None of these equations exist in openpi. If the rule is structural they all fold; if it
was fitted to attn_vec, the ones that differ from attn_vec are where it breaks.
"""
import itertools, re, sys
import numpy as np

sys.path.insert(0, "convert")
from convert_jax_to_pytorch_lora_merged import fold_delta, _letters_only
import openpi.models.lora as lora
import lora_axes

# eqn, weight labels, LoRA axes, what the orphan set should come out as
# The single list both this file and lora_fold_proposition_test.py measure, so the two
# cannot report different counts of the same thing. Six are openpi's own adapters; the
# other nine do not occur in it.
FAMILY = [
    # --- no orphan: the shapes openpi has, and some it does not
    ("BTD,NDH->BTNH",        (-2, -1), "openpi q: extra label is a batch index"),
    ("BSD,2KDH->2BSKH",      (-2, -1), "openpi kv"),
    ("BSD,3KDH->3BSKH",      (-2, -1), "openpi qkv"),
    ("BTF,FD->BTD",          (-2, -1), "openpi ffn linear: plain matmul"),
    ("BTD,GDF->GBTF",        (-2, -1), "openpi ffn gating: extra label batched out"),
    ("BTD,GKDF->GKBTF",      (-2, -1), "two batched extra labels"),
    # --- one orphan
    ("BTNH,NHD->BTD",        (-2, -1), "openpi attn_vec: extra label contracted"),
    ("BTKD,KDH->BTH",        (-2, -1), "same shape, different label and position"),
    ("BTD,NDH->BTH",         (-2, -1), "orphan the input does not carry -- weight summed"),
    ("BSKD,KDH->BSH",        (-2, -1), "orphan adjacent to the LoRA axes"),
    # --- two orphans
    ("BTNKH,NKHD->BTD",      (-2, -1), "two contracted extra labels"),
    ("BTNKD,NKDH->BTH",      (-2, -1), "two, with the other LoRA axis pairing"),
    # --- LoRA axes somewhere other than the last two. The pair has to be one contracted
    #     axis and one output axis; picking two contracted axes is not a factorisation.
    ("BTD,DNH->BTNH",        (0, 2),   "non-trailing axes, no orphan"),
    ("BTNH,HND->BTD",        (0, 2),   "non-trailing axes, orphan N"),
    ("BTND,NDH->BTH",        (1, 2),   "LoRA axes in the middle, orphan N"),
]

RANKS = (1, 3, 8, 16)
SIZES = ((2, 3, 4, 5, 6, 7), (4, 2, 8, 3, 5, 4), (8, 8, 8, 8, 8, 8))
ALPHAS = (1.0, 0.25, 2.0)
SEEDS = (0, 1, 2, 3, 4)


def shapes(eqn, axes, rank, size):
    lhs, rhs, out = re.match("(.*),(.*)->(.*)", eqn).groups()
    dim = {c: size[i % len(size)] + 1 for i, c in enumerate(sorted(set(eqn) - set(",->")))}
    w = [dim[c] for c in rhs]
    a, b = list(w), list(w)
    a[axes[1]] = rank
    b[axes[0]] = rank
    return lhs, rhs, out, dim, w, a, b


print(f"{'equation':<22}{'axes':>8}{'orphan':>10}{'cases':>7}{'max rel':>11}   note")
total, failed = 0, []
for eqn, axes, note in FAMILY:
    e = _letters_only(eqn)
    orphan = lora_axes.orphan_axes(e, axes)
    worst, n = 0.0, 0
    for rank, size, alpha, seed in itertools.product(RANKS, SIZES, ALPHAS, SEEDS):
        lhs, rhs, out, dim, w, sa, sb = shapes(e, axes, rank, size)
        rng = np.random.RandomState(seed)
        A = rng.standard_normal(sa).astype(np.float32)
        B = rng.standard_normal(sb).astype(np.float32)
        x = rng.standard_normal([dim[c] for c in lhs]).astype(np.float32)

        eqn_a, eqn_b = lora_axes.make_lora_eqns(e, axes)
        runtime = alpha * np.einsum(eqn_b, np.einsum(eqn_a, x, A), B)
        merged = np.einsum(e, x, fold_delta(e, A, B, alpha, axes))
        rel = float(np.linalg.norm(runtime - merged) / max(np.linalg.norm(runtime), 1e-12))
        worst = max(worst, rel)
        n += 1
        if not np.isfinite(rel) or rel > 1e-5:
            failed.append((eqn, rank, alpha, seed, rel))
    total += n
    print(f"{eqn:<22}{str(axes):>8}{str(sorted(orphan) or '-'):>10}{n:>7}{worst:>11.2e}   {note}")

print(f"\n{total} cases over {len(FAMILY)} equation topologies "
      f"({sum(1 for _, _, n in FAMILY if n.startswith(chr(111)+chr(112)+chr(101)+chr(110)+chr(112)+chr(105)))} from openpi, "
      f"{sum(1 for _, _, n in FAMILY if not n.startswith(chr(111)+chr(112)+chr(101)+chr(110)+chr(112)+chr(105)))} synthetic), "
      f"{len({tuple(sorted(lora_axes.orphan_axes(_letters_only(q), a))) for q, a, _ in FAMILY})} distinct orphan sets")
print(f"failures above 1e-5: {len(failed)}")
for f in failed[:8]:
    print("   ", f)

print("\n=== control: the ordinary rule, on the same equations ===")
print("If the predicate is structural it should be wrong nowhere: safe equations fold")
print("with W + A@B, unsafe ones do not.\n")
print(f"{'equation':<22}{'safe?':>7}{'naive rel':>12}   verdict")
bad = 0
for eqn, axes, _ in FAMILY:
    e = _letters_only(eqn)
    lhs, rhs, out, dim, w, sa, sb = shapes(e, axes, 4, SIZES[0])
    rng = np.random.RandomState(11)
    A = rng.standard_normal(sa).astype(np.float32)
    B = rng.standard_normal(sb).astype(np.float32)
    x = rng.standard_normal([dim[c] for c in lhs]).astype(np.float32)
    eqn_a, eqn_b = lora_axes.make_lora_eqns(e, axes)
    runtime = np.einsum(eqn_b, np.einsum(eqn_a, x, A), B)
    # the ordinary fold: pair the LoRA axes, leave every other axis alone
    naive = np.einsum(e, x, np.einsum(
        f"{rhs.replace(rhs[axes[1]], 'L')},{rhs.replace(rhs[axes[0]], 'L')}->{rhs}", A, B))
    rel = float(np.linalg.norm(runtime - naive) / max(np.linalg.norm(runtime), 1e-12))
    safe = lora_axes.standard_merge_safe(e, axes)
    ok = (rel < 1e-5) == safe
    bad += not ok
    print(f"{eqn:<22}{str(safe):>7}{rel:>12.2e}   {'consistent' if ok else 'PREDICATE WRONG'}")
print(f"\npredicate disagreed with measurement on {bad} of {len(FAMILY)} topologies")
