"""Orphan-axis check for einsum-structured LoRA (the ICCR paper's criterion).

Vendored from openpi.models.lora so that the converter and tests do not depend on a
patched openpi checkout. The functions are pure string operations on einsum equations.
"""
import re


def make_lora_eqns(eqn: str, axes: tuple[int, int] = (-2, -1), label: str = "L") -> tuple[str, str]:
    """Derive the two LoRA einsums from the base one by relabelling the LoRA axes."""
    if label in eqn:
        raise ValueError(f"{label} already in eqn: {eqn}")
    if not (m := re.match("(.*),(.*)->(.*)", eqn)):
        raise ValueError(f"Unsupported einsum eqn: {eqn}")
    lhs, rhs, out = m.groups()

    a_label, b_label = (rhs[x] for x in axes)

    a_rhs = rhs.replace(b_label, label)
    a_out = out.replace(b_label, label)
    eqn_a = f"{lhs},{a_rhs}->{a_out}"

    b_rhs = rhs.replace(a_label, label)
    eqn_b = f"{a_out},{b_rhs}->{out}"

    return eqn_a, eqn_b


def orphan_axes(eqn: str, axes: tuple[int, int] = (-2, -1), label: str = "L") -> frozenset[str]:
    """Labels the second LoRA einsum contracts that the first one already contracted.

    ``make_lora_eqns`` derives the LoRA equations by string substitution on the base
    equation, and never checks that the result still factors the way ``W + A @ B``
    assumes. It usually does. Whether it does is decided by one thing: what the base
    equation's non-LoRA weight axes do.

    In ``BTD,NDH->BTNH`` the head axis ``N`` appears in the weight, in the output, and
    in both derived equations, so it indexes the contraction rather than being summed
    over -- each head gets its own rank bottleneck and the ordinary fold is exact.

    In ``BTNH,NHD->BTD`` the head axis is contracted by the base equation itself. The
    first derived einsum ``BTNH,NHL->BTL`` therefore consumes it, and the second,
    ``BTL,NLD->BTD``, is left with ``N`` on the right-hand side alone -- present in
    neither its input nor its output. einsum sums such a label away, so every head's B
    reads the same rank vector and the heads are coupled. Folding per head keeps one of
    those terms and drops the rest.

    A non-empty result does not mean the adapter cannot be folded: ``attn_vec_einsum``
    folds exactly once B is summed over ``N`` first. It means the ORDINARY rule is not
    valid and the caller has to supply the rule the contraction actually implies, or
    keep the adapter at runtime. Callers should treat an unrecognised orphan set as a
    reason to stop, not as a reason to guess.

    Scope: this is a structural guard for the equations openpi generates, not a decision
    procedure for einsum in general. Repeated labels, ellipsis broadcasting and
    diagonal extraction are all outside what a set difference can see.
    """
    _, eqn_b = make_lora_eqns(eqn, axes, label)
    lhs_b, rhs_b, out_b = re.match("(.*),(.*)->(.*)", eqn_b).groups()
    return frozenset(set(rhs_b) - set(lhs_b) - set(out_b))


def standard_merge_safe(eqn: str, axes: tuple[int, int] = (-2, -1), label: str = "L") -> bool:
    """Whether ``W + scaling * (A @ B)`` reproduces this adapter's runtime behaviour."""
    return not orphan_axes(eqn, axes, label)
