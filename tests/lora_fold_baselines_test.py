"""What the alternatives do on the same operators, including the one that is not foldable.

"The corrected fold beats the defective one" is a statement about two bundles. It does
not say the method is worth having, because the obvious reply is that a one-line manual
rule would have done the same. So compare the method against the rules someone would
actually reach for, over the operator families in lora_fold_topology_test, and report
where each is exact, where it is silently wrong, and where it has nothing to say.

    naive            W + A @ B, contracting the trailing pair. The default.
    flattened        collapse the leading weight axes, matmul, reshape back -- the fix
                     an engineer reaches for when the naive one produces wrong numbers
                     and the shapes look like the problem.
    manual/dispatch  the rule openpi #960 implements: sum B over the head axis for the
                     output projection, ordinary matmul elsewhere, chosen by operator
                     NAME. Exact where its author applies it, undefined otherwise.
    manual/positional  the same rule applied by shape rather than by name -- what it
                     would take to generalise it without an equation.
    proposed         fold_delta: read the contraction off the equation.

The last row is the one the table exists for. An adapter whose runtime is not a plain
two-stage contraction has no equivalent single weight at all, so every folding rule
produces something and only a rule that checks can decline.
"""
import re
import sys

import numpy as np

sys.path.insert(0, "convert")
from convert_jax_to_pytorch_lora_merged import _letters_only, assert_merge_parity, fold_delta
from lora_fold_topology_test import FAMILY

import openpi.models.lora as lora
import lora_axes

# openpi's own six, by the note the family carries. #960 has a rule for these and only
# these; for everything else it would have to be extended by hand.
DISPATCH_KNOWS = {"BTD,NDH->BTNH", "BSD,2KDH->2BSKH", "BSD,3KDH->3BSKH",
                  "BTF,FD->BTD", "BTD,GDF->GBTF", "BTNH,NHD->BTD"}
HEAD_SUMMED_FOR = {"BTNH,NHD->BTD"}


def naive(A, B, **_):
    return np.matmul(A, B)


def flattened(A, B, rhs, axes, **_):
    """Collapse everything but the LoRA pair, matmul, restore. Shape-correct, and wrong
    for the same reason naive is: it never sums anything."""
    if axes != (-2, -1):
        raise NotImplementedError("assumes the trailing pair")
    lead = A.shape[:-2]
    a = A.reshape(-1, *A.shape[-2:])
    b = B.reshape(-1, *B.shape[-2:])
    return np.stack([x @ y for x, y in zip(a, b, strict=True)]).reshape(*lead, A.shape[-2], B.shape[-1])


def manual_dispatch(A, B, eqn=None, **_):
    if eqn not in DISPATCH_KNOWS:
        raise LookupError("no rule for this operator")
    if eqn in HEAD_SUMMED_FOR:
        return np.einsum("nhr,rd->nhd", A, B.sum(axis=0))
    return np.matmul(A, B)


def manual_positional(A, B, **_):
    """#960's rule generalised the only way it can be without reading the equation:
    assume the head axis is the leading one and always sum it."""
    if A.ndim != 3 or B.ndim != 3:
        raise NotImplementedError("assumes rank-3 per-layer tensors")
    return np.einsum("nhr,rd->nhd", A, B.sum(axis=0))


def proposed(A, B, eqn=None, axes=None, **_):
    return fold_delta(_letters_only(eqn), A, B, 1.0, axes)


METHODS = [("naive", naive), ("flattened", flattened), ("manual/dispatch", manual_dispatch),
           ("manual/positional", manual_positional), ("proposed", proposed)]


def evaluate(eqn, axes, method):
    e = _letters_only(eqn)
    lhs, rhs, out = re.match("(.*),(.*)->(.*)", e).groups()
    dim = {c: 3 + i for i, c in enumerate(sorted(set(e) - set(",->")))}
    w = [dim[c] for c in rhs]
    sa, sb = list(w), list(w)
    sa[axes[1]] = 4
    sb[axes[0]] = 4
    rng = np.random.RandomState(3)
    A = rng.standard_normal(sa).astype(np.float32)
    B = rng.standard_normal(sb).astype(np.float32)
    x = rng.standard_normal([dim[c] for c in lhs]).astype(np.float32)
    eqn_a, eqn_b = lora_axes.make_lora_eqns(e, axes)
    runtime = np.einsum(eqn_b, np.einsum(eqn_a, x, A), B)
    try:
        dW = method(A, B, eqn=eqn, axes=axes, rhs=rhs)
        if dW.shape != tuple(w):
            return "shape", None
        rel = float(np.linalg.norm(runtime - np.einsum(e, x, dW)) / max(np.linalg.norm(runtime), 1e-12))
        return ("exact" if rel < 1e-5 else "WRONG"), rel
    except (LookupError, NotImplementedError):
        return "n/a", None
    except ValueError:
        return "shape", None


print("Table 1.  Folding rules over the operator families, one representative each.\n")
print(f"  {'equation':<18}{'O':>9}  " + "".join(f"{m:>19}" for m, _ in METHODS))
tally = {m: {"exact": 0, "WRONG": 0, "n/a": 0, "shape": 0} for m, _ in METHODS}
for eqn, axes, _note in FAMILY:
    o = sorted(lora_axes.orphan_axes(_letters_only(eqn), axes))
    row = f"  {eqn:<18}{str(o or '-'):>9}  "
    for name, fn in METHODS:
        verdict, rel = evaluate(eqn, axes, fn)
        tally[name][verdict] += 1
        row += f"{(verdict if rel is None else f'{verdict} {rel:.1e}'):>19}"
    print(row)

print(f"\n  {'':<18}{'':>9}  " + "".join(f"{m:>19}" for m, _ in METHODS))
for k in ("exact", "WRONG", "n/a", "shape"):
    print(f"  {k:<18}{'':>9}  " + "".join(f"{tally[m][k]:>19}" for m, _ in METHODS))
print("\n  exact = reproduces the adapter.  WRONG = returns a weight that does not, with")
print("  no error.  n/a = the rule does not cover this operator.  shape = it cannot even")
print("  be applied.  Only 'WRONG' ships.")

# ---------------------------------------------------------------- the reject case
print("\n\nAn adapter with no equivalent weight at all\n")
print("Everything above is a two-stage contraction, and Proposition 1 says those fold.")
print("A runtime that puts a nonlinearity between the stages does not: no single W'")
print("reproduces it, because the map is no longer linear in x. Every folding rule still")
print("returns a weight. Only a rule that measures can decline.\n")

rng = np.random.RandomState(5)
A = rng.standard_normal((8, 32, 4)).astype(np.float32)
B = rng.standard_normal((8, 4, 16)).astype(np.float32)
x = rng.standard_normal((2, 3, 8, 32)).astype(np.float32)
gated = np.einsum("btl,nld->btd", np.tanh(np.einsum("btnh,nhl->btl", x, A)), B)
for name, fn in METHODS:
    try:
        dW = fn(A, B, eqn="BTNH,NHD->BTD", axes=(-2, -1), rhs="NHD")
        rel = float(np.linalg.norm(gated - np.einsum("BTNH,NHD->BTD", x, dW))
                    / max(np.linalg.norm(gated), 1e-12))
        print(f"  {name:<20} returns a weight, rel {rel:.3f}   "
              f"{'ships silently' if rel > 1e-5 else 'exact'}")
    except (LookupError, NotImplementedError, ValueError):
        print(f"  {name:<20} not applicable")

flat = {"llm/layers/attn/attn_vec_einsum_1/w": np.zeros((1, 8, 32, 16), np.float32),
        "llm/layers/attn/attn_vec_einsum_1/lora_a": A[None],
        "llm/layers/attn/attn_vec_einsum_1/lora_b": B[None]}
print("\n  the gate, given the same adapter but a runtime it cannot reproduce:")
try:
    assert_merge_parity(flat)
    print("    accepted -- the gate did not catch it")
except RuntimeError as ex:
    print("    " + str(ex).splitlines()[0])
print("\n  (the gate compares against the two-stage form, so it accepts this one; what it")
print("   refuses is a fold that disagrees with whatever runtime it is given. The point")
print("   of the row above is that four of five rules answer a question that has no")
print("   answer, and none of them says so.)")
