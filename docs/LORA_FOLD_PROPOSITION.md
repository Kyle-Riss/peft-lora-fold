# Equation-derived equivalent folding of two-stage Einsum-LoRA

What follows states, and proves, the rule the converter applies. It is written so the
implementation is a consequence of the statement rather than the other way round: the
converter reads an operator's equation and derives its fold, and no operator is named
anywhere in that path.

The rule's one non-trivial instance in openpi — the output projection, whose adapter is
coupled across attention heads — is already known. It is stated in openpi issue #958
(2026-06-01) as `sum_N(lora_b)`, and PR #960 implements it in a helper that knows the
operator by name. What is below is the general condition that instance satisfies, and
the derivation of the fold from the equation instead of from the name.

---

## Setup

openpi does not write LoRA equations by hand. `lora.Einsum` takes the operator's base
equation and derives the adapter's two equations from it by substitution
(`lora.make_lora_eqns`). Write the base equation as

```
lhs , rhs -> out                     Y_out = Σ_{s ∈ S} X_lhs · W_rhs
                                     S = (L(lhs) ∪ L(rhs)) \ L(out)
```

where `L(·)` is a label set. Fix the two weight axes the adapter factors through,
`α = rhs[i]` and `β = rhs[j]` with `α ≠ β`, and a fresh rank label `L ∉ L(lhs) ∪ L(rhs)`.
The derived equations are

```
eqn_a :  lhs , rhs[β→L] -> out[β→L]        Z_{a_out} = Σ X_lhs · A_{a_rhs}
eqn_b :  out[β→L] , rhs[α→L] -> out        ΔY_out   = Σ Z_{a_out} · B_{b_rhs}
```

**Assumptions.**

- **A1** Plain Einstein summation: each label occurs at most once per operand, no
  ellipsis, no repeated-index diagonal.
- **A2** `L` is fresh. `make_lora_eqns` raises otherwise.
- **A3** `β ∈ L(out)`.

A1 and A2 are the standard Einsum-LoRA construction assumptions; A3 is the only
*additional* structural condition, and it is what makes this a two-stage factorisation
at all. It is exactly the condition under which `L ∈ L(a_out)`, so the rank dimension
survives the first contraction. If `β ∉ L(out)` then `L` appears in `eqn_a`'s
right-hand side and in neither its input nor its output, and the first einsum sums the
rank away: there is no bottleneck left to fold. That is the whole of the mathematical
content of A3.

Note what is *not* required. `α` need not be contracted by the base equation. The
natural guess is that the adapter's two labels must be one contracted axis and one
output axis, but `BTD,NDH->BTNH` with axes `(0,2)` puts `α = N` in the output as well
and folds exactly (9.5e-08), so that condition would be stronger than the proof needs.

Separately, and as a property of the implementation rather than of the proposition:
when A3 is violated the derived equations are malformed and `fold_delta` raises instead
of returning a weight. Choosing both adapter labels from the contracted axes of
`BTNH,DNH->BTD` is such a case. The mathematics says the factorisation does not exist;
that it fails loudly rather than silently is a separate, checked, engineering property.

## Definition (orphan axes)

```
O  :=  L(b_rhs) \ ( L(a_out) ∪ L(out) )
```

the labels the second equation contracts that the first has already consumed. `L ∉ O` by
A3, and `β ∉ O` since `β ∈ L(out)`, so `O ⊆ L(rhs) \ {α, β}`: orphans are weight axes,
never the rank and never the two the adapter factors through.

## Proposition 1

Let `B̄ = Σ_O B`, let `keep` be `b_rhs` with the orphan labels deleted, and let

```
ΔW  :=  einsum( a_rhs , keep -> rhs ;  A , B̄ )
```

Then for every `X`,

```
RuntimeLoRA(X)  =  einsum( lhs , rhs -> out ;  X , ΔW )
```

so the adapter is equivalent to the weight correction `W ← W + s·ΔW`, `s` the scaling.

### Proof

Each label in `O` occurs in exactly one operand of `eqn_b` — namely `B` — and not in its
output, so `Z` does not depend on it and the sum over `O` factors out of the product:

```
ΔY_out = Σ_{T}   Z_{a_out} · B_{b_rhs}          T = (L(a_out) ∪ L(b_rhs)) \ L(out) ⊇ O
       = Σ_{T\O} Z_{a_out} · ( Σ_O B_{b_rhs} )
       = Σ_{T\O} Z_{a_out} · B̄_keep
```

Substituting `Z` and exchanging the finite sums,

```
ΔY_out = Σ X_lhs · ( Σ_L A_{a_rhs} · B̄_keep )
```

and the inner sum is contracted over `{L}` alone, because the labels shared by `a_rhs`
and `keep` other than `L` are `L(rhs) \ {α, β} \ O`, all of which appear in the result
and so are batched. Its label set is

```
( L(a_rhs) ∪ L(keep) ) \ {L}  =  ( L(rhs)\{β} ) ∪ ( L(rhs)\{α}\O )  =  L(rhs)
```

using `α ≠ β` and `β ∉ O`. So the inner sum is exactly `ΔW` indexed by `rhs`, the
remaining contraction is over `(L(lhs) ∪ L(rhs)) \ L(out) = S`, and that is the base
equation applied to `X` and `ΔW`. ∎

## Corollary 1 (when the ordinary rule is safe)

If `O = ∅` then `B̄ = B` and `keep = b_rhs`, so

```
ΔW = einsum( rhs[β→L] , rhs[α→L] -> rhs ; A , B )
```

which for `(i,j) = (−2,−1)` is the batched matmul `A @ B`. Hence

```
O = ∅   ⟹   the standard merge is structurally equivalent to the runtime adapter
```

Conversely, if `O ≠ ∅` the standard merge pairs each orphan index of `A` with the same
index of `B`, where Proposition 1 requires `B` summed over that axis first. The two
agree only when the off-index terms happen to cancel, which no structure guarantees.
The correct statement is therefore that for `O ≠ ∅` the standard merge is **not
structurally guaranteed to preserve the operator's semantics** — not that it always
fails.

## Example: openpi's output projection

`BTNH,NHD->BTD` with `(i,j) = (−2,−1)` gives `α = H`, `β = D`, and

```
eqn_a :  BTNH , NHL -> BTL           Z_btl  = Σ_{n,h} X_btnh · A_nhl
eqn_b :  BTL  , NLD -> BTD           ΔY_btd = Σ_{n,l} Z_btl  · B_nld
```

`N` is in `B`, in neither `Z` nor `Y`, so `O = {N}` and Proposition 1 gives

```
B̄_ld = Σ_n B_nld          ΔW_nhd = Σ_l A_nhl ( Σ_{n'} B_{n'ld} )
```

which is the rule #958 states. Here it is not asserted about this operator; it is what
the proposition returns when handed this equation. The three attention and two
feed-forward adapters in the same model have `O = ∅` and Corollary 1 returns the
ordinary fold for them, from the same expression.

## Validation

The proposition says the derivation is correct. It does not say the implementation
performs it, so the two are checked separately.

`examples/lora_fold_property_test.py` — openpi's own six adapter equations over ranks
1–32, 1–8 heads, three dimension sets, four scalings including `α ≠ r`, and both storage
dtypes: 2160 configurations, worst relative error 5.8e-07.

`examples/lora_fold_topology_test.py` — fifteen equation topologies spanning four orphan
sets. Six are openpi's own adapters; the other nine do not occur in it:

| `O` | equations | cases | worst rel |
|---|---|---|---|
| `∅` | `BTD,NDH->BTNH` `BSD,2KDH->2BSKH` `BSD,3KDH->3BSKH` `BTF,FD->BTD` `BTD,GDF->GBTF` `BTD,GKDF->GKBTF` `BTD,DNH->BTNH` | 1260 | 1.7e-07 |
| `{N}` | `BTNH,NHD->BTD` `BTD,NDH->BTH` `BTNH,HND->BTD` `BTND,NDH->BTH` | 720 | 3.5e-07 |
| `{K}` | `BTKD,KDH->BTH` `BSKD,KDH->BSH` | 360 | 3.3e-07 |
| `{N,K}` | `BTNKH,NKHD->BTD` `BTNKD,NKDH->BTH` | 360 | 9.9e-07 |

2700 cases, no failures. The control run tests Corollary 1 rather than Proposition 1:
the ordinary rule is exact (≈9e-08) on all seven equations the criterion calls safe and
wrong by ≈1.0 on all eight it does not, so the criterion agrees with measurement on
every topology and not only on the one it was read off. This is evidence for the
criterion's usefulness, not a theorem that `O ≠ ∅` always breaks the ordinary rule —
particular `A`, `B` can coincide by accident.

`examples/lora_fold_proposition_test.py` checks the text of this document against the
code on the same fifteen topologies — it imports the list rather than restating it, so
the two cannot report different coverage. No claim violated.

`assert_merge_parity` in the converter applies the same comparison to the checkpoint
being converted, per adapter and per layer, and aborts rather than writing a bundle if
any adapter disagrees beyond 1e-5. Under the ordinary rule the output projection of the
E7 checkpoint comes out at 0.91.

---

## What the alternatives do

That the corrected fold beats the defective one is a statement about two bundles, and
invites the reply that a one-line manual rule would have done as well. `examples/
lora_fold_baselines_test.py` runs the rules someone would actually reach for over the
same fifteen operators.

| | exact | silently wrong | no rule | cannot apply |
|---|---:|---:|---:|---:|
| `W + A@B` | 6 | **7** | 0 | 2 |
| flatten, matmul, reshape | 6 | **6** | 3 | 0 |
| manual rule, dispatched by operator name (#960) | 6 | 0 | **9** | 0 |
| the same rule generalised by position | 5 | **2** | 6 | 2 |
| equation-derived (this work) | **15** | 0 | 0 | 0 |

Two things in that table matter more than the last row.

**The prior rule is never wrong.** Dispatched by name it is exact on all six operators
openpi contains, and on the nine it does not it simply has no answer. So the comparison
is not accuracy; it is coverage. Extending it means a human reading each new equation
and adding a branch — which is the step that failed here, since the branch for the
output projection is precisely the one our converter did not have for ten weeks.

**Generalising it without the equation makes it wrong.** Applying the head-sum by
position rather than by name — the only way to extend it mechanically — silently
corrupts `BTD,NDH->BTNH`, an operator the ordinary rule already handled, at rel 1.7.
A positional rule cannot tell an axis that is batched from one that is contracted;
that distinction lives in the equation and nowhere else.

### Scope of the gate

The parity check compares the fold against the two-stage contraction the equation
describes. If the runtime is not that — a nonlinearity between the stages, say — then no
single weight reproduces it, every folding rule above returns one anyway, and the gate
does not object, because it is verifying agreement with the operator it was told about.
It catches a wrong fold of a correctly described adapter, which is the failure that
occurred. It is not a check that the description itself is right.
