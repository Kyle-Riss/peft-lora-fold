"""Check the proposition's claims as written, not just the code that implements it.

Three statements in the text are checkable and worth checking, because a proof that
disagrees with the implementation is worse than no proof: O never contains the rank
label or the two adapter labels; A3 is exactly the condition under which L survives
into Z; and the label set of the derived dW is exactly rhs.
"""
import re, sys
sys.path.insert(0, "convert")
import openpi.models.lora as lora
import lora_axes
from convert_jax_to_pytorch_lora_merged import ADAPTER_EQNS, _letters_only

from lora_fold_topology_test import FAMILY

# The same list the topology test measures, so the two cannot disagree on what was
# covered. `_letters_only` only renames openpi's digit labels; it changes no contraction.
EQS = [(_letters_only(eqn), axes) for eqn, axes, _ in FAMILY]

bad = 0
print(f"{'equation':<20}{'O':>10}{'L∉O':>6}{'α,β∉O':>7}{'A3':>5}{'L(dW)=rhs':>11}")
for eqn, axes in EQS:
    lhs, rhs, out = re.match("(.*),(.*)->(.*)", eqn).groups()
    a, b = rhs[axes[0]], rhs[axes[1]]
    eqn_a, eqn_b = lora_axes.make_lora_eqns(eqn, axes)
    _, a_rhs, a_out = re.match("(.*),(.*)->(.*)", eqn_a).groups()
    _, b_rhs, _ = re.match("(.*),(.*)->(.*)", eqn_b).groups()
    O = lora_axes.orphan_axes(eqn, axes)
    keep = "".join(c for c in b_rhs if c not in O)
    c1 = "L" not in O
    c2 = a not in O and b not in O
    c3 = ("L" in a_out) == (b in out)          # A3 <=> rank survives into Z
    c4 = (set(a_rhs) | set(keep)) - {"L"} == set(rhs)
    bad += not all((c1, c2, c3, c4))
    print(f"{eqn:<20}{str(sorted(O) or '-'):>10}{str(c1):>6}{str(c2):>7}{str(c3):>5}{str(c4):>11}")
print(f"\nclaims violated: {bad} of {len(EQS)}")
