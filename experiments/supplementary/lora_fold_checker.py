"""Reference checker for the orphan-axis criterion and equation-derived lowering.

Supplementary material. Standalone: numpy only, no project dependency.

A LoRA wrapper is specified by three einsum equations (Definition 1): the base operator,
the adapter's input projection, and its output projection. Everything below is read off
those three strings. No operator name, shape or project is consulted, which is the point
-- the defect this checks for was introduced by a rule keyed on operator names.

    >>> r = check("BTNH,NHD->BTD", "BTNH,NHL->BTL", "BTL,NLD->BTD")
    >>> r.orphan, r.verdict
    ({'N'}, 'UNSAFE')
    >>> r.corrected
    'NHL,LD->NHD'

Caveat: the verdict is taken from the equations alone, so it cannot see that an orphan
axis of size one folds exactly anyway (Theorem 1(b)), nor that particular weights may
cancel the cross terms (Theorem 1(c)). Both are conservative: the checker never accepts
a fold that is unsafe, and may refuse one that happens to be safe.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

__all__ = ["check", "corrected_fold", "ordinary_fold", "Result"]


@dataclass(frozen=True)
class Result:
    orphan: set[str]      # labels B carries that stage 1 has already contracted
    rank: set[str]        # the low-rank labels shared by the two adapter stages
    verdict: str          # "SAFE" if the ordinary fold is guaranteed exact, else "UNSAFE"
    corrected: str        # einsum that builds the equivalent weight delta
    ordinary: str         # einsum the conventional W + AB rule would use


def _split(eqn: str) -> tuple[str, str, str]:
    m = re.match(r"(.*),(.*)->(.*)", eqn.replace(" ", ""))
    if not m:
        raise ValueError(f"not a binary einsum: {eqn!r}")
    return m.groups()


def _letters_only(eqn: str) -> str:
    """Rename digit labels. openpi stacks k/v on a literal '2'; numpy rejects digits."""
    spare = (c for c in "zyxwvu" if c not in eqn)
    seen: dict[str, str] = {}
    return "".join(seen.setdefault(c, next(spare)) if c.isdigit() else c for c in eqn)


def check(base: str, stage_a: str, stage_b: str) -> Result:
    """Read the orphan-axis structure of a wrapper off its three equations."""
    base, stage_a, stage_b = (_letters_only(e) for e in (base, stage_a, stage_b))
    _, w, out = _split(base)
    _, a, out_a = _split(stage_a)
    lhs_b, b, out_b = _split(stage_b)

    if lhs_b != out_a:
        raise ValueError(f"the stages do not compose: {out_a!r} then {lhs_b!r}")
    if out_b != out:
        raise ValueError(f"stage 2 must land on the base output: {out_b!r} vs {out!r}")

    # A label of B that stage 1 already contracted, and that the output does not carry,
    # is summed away by stage 2 -- it has no partner to index against.
    orphan = set(b) - set(out_a) - set(out)
    rank = (set(out_a) & set(b)) - set(out)
    keep = "".join(c for c in b if c not in orphan)
    return Result(
        orphan=orphan,
        rank=rank,
        verdict="SAFE" if not orphan else "UNSAFE",
        corrected=f"{a},{keep}->{w}",
        ordinary=f"{a},{b}->{w}",
    )


def _orphan_positions(stage_b: str, orphan: set[str]) -> tuple[int, ...]:
    _, b, _ = _split(_letters_only(stage_b))
    return tuple(i for i, c in enumerate(b) if c in orphan)


def corrected_fold(base: str, stage_a: str, stage_b: str,
                   A: np.ndarray, B: np.ndarray, scaling: float = 1.0) -> np.ndarray:
    """The weight delta equivalent to running the adapter: sum B over O, then contract."""
    r = check(base, stage_a, stage_b)
    axes = _orphan_positions(stage_b, r.orphan)
    return scaling * np.einsum(r.corrected, A, B.sum(axis=axes) if axes else B)


def ordinary_fold(base: str, stage_a: str, stage_b: str,
                  A: np.ndarray, B: np.ndarray, scaling: float = 1.0) -> np.ndarray:
    """What W + AB produces. Equal to `corrected_fold` exactly when the verdict is SAFE."""
    return scaling * np.einsum(check(base, stage_a, stage_b).ordinary, A, B)


if __name__ == "__main__":
    CASES = [
        ("pi0.5 attention output", "BTNH,NHD->BTD", "BTNH,NHL->BTL", "BTL,NLD->BTD"),
        ("pi0.5 query projection", "BTD,NDH->BTNH", "BTD,NDL->BTNL", "BTNL,NLH->BTNH"),
        ("grouped-query output", "BTKGH,KGHD->BTD", "BTKGH,KGHL->BTKL", "BTKL,KGLD->BTD"),
    ]
    rng = np.random.default_rng(0)
    print(f"{'wrapper':<24}{'orphan':>10}{'verdict':>10}{'ordinary':>12}{'corrected':>12}")
    for name, base, sa, sb in CASES:
        r = check(base, sa, sb)
        dim = {c: 2 + i % 4 for i, c in enumerate(sorted(set(base + sa + sb) - set(",->")))}
        dim.update({c: 3 for c in r.rank})
        shape = lambda e: [dim[c] for c in _split(_letters_only(e))[1]]  # noqa: E731
        A, B = rng.standard_normal(shape(sa)), rng.standard_normal(shape(sb))
        x = rng.standard_normal([dim[c] for c in _split(_letters_only(base))[0]])
        runtime = np.einsum(_letters_only(sb), np.einsum(_letters_only(sa), x, A), B)
        rel = lambda d: float(np.linalg.norm(  # noqa: E731
            np.einsum(_letters_only(base), x, d) - runtime) / np.linalg.norm(runtime))
        print(f"{name:<24}{str(sorted(r.orphan)) or '[]':>10}{r.verdict:>10}"
              f"{rel(ordinary_fold(base, sa, sb, A, B)):>12.1e}"
              f"{rel(corrected_fold(base, sa, sb, A, B)):>12.1e}")
