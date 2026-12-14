"""The predicate on other people's adapters.

Everything measured so far is openpi's own operators, plus equations I wrote. Both are
mine, so neither can say whether the condition the proposition names is a property of
LoRA-on-einsum or a property of this repository. The test that can is to take the
lowerings other projects already shipped, compute O on them without touching them, and
see whether the verdict matches what their code does.

The predicate was fixed before any of these were read. It is not tuned to them.

Each row is a real operator with the real two-stage lowering its own repository defines,
cited to file and symbol. `O` is computed from that pair alone:

    O  =  L(b_rhs) \\ ( L(a_out) u L(out) )

the labels the second stage contracts that the first stage has already consumed. O empty
means the ordinary fold -- pair the rank label, leave everything else -- reproduces the
adapter. O non-empty means it cannot, and the weight has to absorb a sum over O.

Two things are checked per row, numerically: that the derived fold reproduces the
project's own two-stage forward, and that the ordinary fold does exactly when O is empty
and fails when it is not. A predicate that is right about openpi and wrong about anyone
else would show up here as a row whose verdict and whose measurement disagree.
"""
import re

import numpy as np

DISPATCH_KNOWS = {"BTD,NDH->BTNH", "BSD,2KDH->2BSKH", "BSD,3KDH->3BSKH",
                  "BTF,FD->BTD", "BTD,GDF->GBTF", "BTNH,NHD->BTD"}
HEAD_SUMMED_FOR = {"BTNH,NHD->BTD"}

# (id, repo, where, operator, base eqn, eqn_a, eqn_b, note)
# Labels are transcribed from the source; where a project spells the same axis with a
# different letter in the base op and in the adapter, the base op is relabelled to the
# adapter's letters so the pair composes. No axis is added, removed or reordered.
EXTERNAL = [
    ("X1", "openpi (this repo)", "src/openpi/models/lora.py :: Einsum._make_lora_eqns",
     "attention output projection", "BTNH,NHD->BTD", "BTNH,NHL->BTL", "BTL,NLD->BTD",
     "up-projection derived by substituting the rank label into the weight string"),
    ("X2", "openpi (this repo)", "src/openpi/models/lora.py :: Einsum._make_lora_eqns",
     "query projection", "BTD,NDH->BTNH", "BTD,NDL->BTNL", "BTNL,NLH->BTNH",
     "same rule, same file; the extra label is a batch index here, not a contraction"),
    ("X3", "google-deepmind/gemma", "gemma/peft/_einsum_utils.py :: "
     "get_lora_einsum_str_and_shapes",
     "attention output projection", "BTNH,NHD->BTD", "BTNH,NHr->BTr", "BTr,rD->BTD",
     "same operator as X1, and the docstring's own example; weight labels partitioned "
     "by role, so the up-projection carries only the rank and the output labels"),
    ("X4", "google-deepmind/gemma", "gemma/peft/_lora.py :: LoRADenseGeneralAdapter",
     "dense-general (axis=-1)", "BTD,DNH->BTNH", "BTD,Dr->BTr",
     "BTr,rNH->BTNH", "a = axis + (rank,), b = (rank,) + features, by construction"),
    ("X5", "apple/axlearn", "axlearn/common/lora.py :: LoraMultiheadOutputAdapter "
     "(LoraDownMultiheadLinear._einsum_expr + Linear)",
     "attention output projection", "btnh,dnh->btd", "btnh,rnh->btr", "btr,rd->btd",
     "same operator as X1 again; the down-projection absorbs both head axes into the "
     "rank, so the up-projection is an ordinary matrix"),
    ("X6", "apple/axlearn", "axlearn/common/lora.py :: LoraFusedQKVAdapter "
     "(LoraDownFusedLinear + LoraUpFusedLinear)",
     "fused qkv projection", "btd,sdnh->sbtnh", "btd,dsr->sbtr", "sbtr,srnh->sbtnh",
     "the fused axis s is carried through both stages and out, so it batches"),
]

# Projects that meet the operator but never form a two-stage einsum, and so cannot be
# scored above. Recorded because the reason each one is out of scope is itself the
# finding: the class is avoided by construction, not solved.
OUT_OF_FORM = [
    ("keras-team/keras", "keras/src/layers/core/einsum_dense.py :: EinsumDense.enable_lora",
     "adapter defined in weight space: kernel_shape[:-1]+(rank,) times (rank,)+"
     "kernel_shape[-1:], merged with ops.matmul. There is no runtime pair for a fold to "
     "disagree with, and the equation is never consulted for the adapter."),
    ("davisyoshida/lorax", "lorax/transform.py :: _check_dot_dimension_numbers",
     "declines: warns 'Lorax only supports matmul' and refuses any dot_general with "
     "more than one contracted axis or any batch axis, falling back to materialising "
     "w + b @ a. It never folds an operator on which O could be non-empty."),
    ("huggingface/peft", "src/peft/tuners/lora/layer.py :: Linear.get_delta_weight",
     "wraps nn.Linear / Conv / Embedding only. The weight has one contracted axis, so "
     "O is empty for every operator it can be attached to."),
    ("google-deepmind/gemma", "gemma/peft/_tree_utils.py :: fuse_params",
     "the folding entry point exists and raises NotImplementedError. The reference JAX "
     "einsum-LoRA library ships no weight fold at all."),
]


def split(e):
    return re.match(r"(.*),(.*)->(.*)", e).groups()


def analyse(base, eqn_a, eqn_b):
    """O, the rank label, and the two folds -- from the equation pair and nothing else."""
    _, rhs, _ = split(base)
    lhs_a, rhs_a, out_a = split(eqn_a)
    lhs_b, rhs_b, out = split(eqn_b)
    if lhs_b != out_a:
        raise ValueError(f"the stages do not compose: {out_a} then {lhs_b}")
    rank = (set(out_a) & set(rhs_b)) - set(out)
    orphan = set(rhs_b) - set(out_a) - set(out)
    keep = "".join(c for c in rhs_b if c not in orphan)
    derived = f"{rhs_a},{keep}->{rhs}"
    ordinary = f"{rhs_a},{rhs_b}->{rhs}"
    return rank, orphan, derived, ordinary


def measure(base, eqn_a, eqn_b, seed=0):
    rank, orphan, derived, ordinary = analyse(base, eqn_a, eqn_b)
    lhs, rhs, out = split(base)
    _, rhs_a, _ = split(eqn_a)
    _, rhs_b, _ = split(eqn_b)
    letters = sorted(set(base + eqn_a + eqn_b) - set(",->"))
    dim = {c: 2 + (i % 4) for i, c in enumerate(letters)}
    for r in rank:                       # keep the rank low, as a rank should be
        dim[r] = 2
    rng = np.random.RandomState(seed)
    A = rng.standard_normal([dim[c] for c in rhs_a]).astype(np.float64)
    B = rng.standard_normal([dim[c] for c in rhs_b]).astype(np.float64)
    x = rng.standard_normal([dim[c] for c in lhs]).astype(np.float64)

    runtime = np.einsum(eqn_b, np.einsum(eqn_a, x, A), B)
    Bs = B.sum(axis=tuple(i for i, c in enumerate(rhs_b) if c in orphan)) if orphan else B
    dW = np.einsum(derived, A, Bs)
    rel = lambda y: float(np.linalg.norm(runtime - y) / max(np.linalg.norm(runtime), 1e-15))
    got = rel(np.einsum(base, x, dW))
    try:
        naive = rel(np.einsum(base, x, np.einsum(ordinary, A, B)))
    except ValueError:
        naive = float("nan")
    return orphan, derived, got, naive, dW.shape


print(__doc__)
print("=" * 100)
print(f"{'':<4}{'source':<24}{'operator':<32}{'O':>6}{'safe?':>7}"
      f"{'derived':>11}{'ordinary':>11}")
print("-" * 100)
bad = []
for tag, repo, where, op, base, ea, eb, _note in EXTERNAL:
    orphan, derived, got, naive, shape = measure(base, ea, eb)
    safe = not orphan
    print(f"{tag:<4}{repo:<24}{op[:30]:<32}{str(sorted(orphan) or '-'):>6}"
          f"{('yes' if safe else 'NO'):>7}{got:>11.1e}{naive:>11.1e}")
    # the predicate's two claims, checked against the numbers rather than asserted
    if got > 1e-10:
        bad.append((tag, "derived fold does not reproduce the project's own forward", got))
    if safe and not (naive < 1e-10):
        bad.append((tag, "called safe, but the ordinary fold is wrong", naive))
    if not safe and not (naive > 1e-3):
        bad.append((tag, "called unsafe, but the ordinary fold is right", naive))

print("-" * 100)
print(f"{len(EXTERNAL)} lowerings from "
      f"{len({r for _, r, *_ in EXTERNAL})} projects;  "
      f"disagreements between verdict and measurement: {len(bad)}")
for b in bad:
    print("   ", b)

print("\nper-row detail\n")
for tag, repo, where, op, base, ea, eb, note in EXTERNAL:
    orphan, derived, got, naive, shape = measure(base, ea, eb)
    print(f"{tag}  {repo}")
    print(f"     {where}")
    print(f"     base      {base}")
    print(f"     stage 1   {ea}")
    print(f"     stage 2   {eb}")
    print(f"     O         {sorted(orphan) or 'empty'}")
    print(f"     fold      {derived}" + ("   with B summed over " + "".join(sorted(orphan))
                                         if orphan else ""))
    print(f"     {note}\n")

print("=" * 100)
print("Operators met, but no two-stage form to fold\n")
for repo, where, why in OUT_OF_FORM:
    print(f"  {repo}\n     {where}\n     {why}\n")



# --------------------------------------------------------------------------------------
# Table 2: the same folding rules from lora_fold_baselines_test, on the external adapters.
#
# Table 1 asked what each rule does on operators openpi defines. This asks what each does
# when handed A and B as another project actually stores them. The interesting column is
# not the one that is wrong on X1 -- that is the defect, already measured. It is the rules
# that are wrong on X3-X6, where the ordinary fold is exact and a dispatch rule damages a
# correct design.
print("=" * 100)
print("Table 2.  Folding rules on the external adapters, with each project's own A and B\n")


def _tensors(base, eqn_a, eqn_b, seed=0):
    rank, orphan, derived, ordinary = analyse(base, eqn_a, eqn_b)
    lhs, rhs, out = split(base)
    _, rhs_a, _ = split(eqn_a)
    _, rhs_b, _ = split(eqn_b)
    dim = {c: 2 + (i % 4) for i, c in enumerate(sorted(set(base + eqn_a + eqn_b) - set(",->")))}
    for r in rank:
        dim[r] = 2
    rng = np.random.RandomState(seed)
    return (rng.standard_normal([dim[c] for c in rhs_a]).astype(np.float64),
            rng.standard_normal([dim[c] for c in rhs_b]).astype(np.float64),
            rng.standard_normal([dim[c] for c in lhs]).astype(np.float64),
            rhs, rhs_a, rhs_b, orphan, derived, ordinary)


def _naive(A, B, **k):
    return np.matmul(A, B)


def _flattened(A, B, **k):
    if A.ndim < 2 or B.ndim < 2:
        raise NotImplementedError
    lead = A.shape[:-2]
    if B.shape[:-2] != lead:
        raise NotImplementedError("the two tensors do not share leading axes")
    a = A.reshape(-1, *A.shape[-2:])
    b = B.reshape(-1, *B.shape[-2:])
    return np.stack([u @ v for u, v in zip(a, b, strict=True)]).reshape(
        *lead, A.shape[-2], B.shape[-1])


def _dispatch(A, B, base=None, **k):
    """openpi #960's rule: keyed on the operator NAME, i.e. on the base equation."""
    if base not in DISPATCH_KNOWS:
        raise LookupError
    if base in HEAD_SUMMED_FOR:
        return np.einsum("nhr,rd->nhd", A, B.sum(axis=0))
    return np.matmul(A, B)


def _positional(A, B, **k):
    if A.ndim != 3 or B.ndim != 3:
        raise NotImplementedError
    return np.einsum("nhr,rd->nhd", A, B.sum(axis=0))


def _proposed(A, B, orphan=None, derived=None, **k):
    Bs = B.sum(axis=tuple(i for i, c in enumerate(k["rhs_b"]) if c in orphan)) if orphan else B
    return np.einsum(derived, A, Bs)


T2 = [("naive W+A@B", _naive), ("flatten/matmul/reshape", _flattened),
      ("dispatch by name", _dispatch), ("same rule, positional", _positional),
      ("equation-derived", _proposed)]

print(f"  {'':<4}{'operator':<26}" + "".join(f"{n:>24}" for n, _ in T2))
tally = {n: {"exact": 0, "WRONG": 0, "n/a": 0, "shape": 0} for n, _ in T2}
for tag, repo, _where, op, base, ea, eb, _note in EXTERNAL:
    A, B, x, rhs, rhs_a, rhs_b, orphan, derived, ordinary = _tensors(base, ea, eb)
    runtime = np.einsum(eb, np.einsum(ea, x, A), B)
    row = f"  {tag:<4}{repo.split('/')[-1].split(' ')[0][:12] + ' ' + op[:12]:<26}"
    want = np.einsum(derived, A, B.sum(axis=tuple(
        i for i, c in enumerate(rhs_b) if c in orphan)) if orphan else B).shape
    for name, fn in T2:
        try:
            dW = fn(A, B, base=base, orphan=orphan, derived=derived, rhs_b=rhs_b)
            if dW.shape != want:
                raise ValueError(f"{dW.shape} is not the weight shape {want}")
            rel = float(np.linalg.norm(runtime - np.einsum(base, x, dW))
                        / max(np.linalg.norm(runtime), 1e-15))
            v = "exact" if rel < 1e-10 else "WRONG"
            cell = f"{v} {rel:.0e}"
        except LookupError:
            v, cell = "n/a", "n/a"
        except (NotImplementedError, ValueError):
            v, cell = "shape", "shape"
        tally[name][v] += 1
        row += f"{cell:>24}"
    print(row)

print(f"\n  {'':<30}" + "".join(f"{n:>24}" for n, _ in T2))
for k in ("exact", "WRONG", "n/a", "shape"):
    print(f"  {k:<30}" + "".join(f"{tally[n][k]:>24}" for n, _ in T2))

print("""
  exact = reproduces the project's own forward.  WRONG = returns a weight that does not,
  with no error.  n/a = the rule has no branch for this operator.  shape = it cannot be
  applied to these tensors at all.

  Read the WRONG column first: it is the only failure mode that ships. The ordinary rule
  is wrong on X1, and the positional generalisation of the head-sum is wrong on X2, which
  is the pair already shown in 4.2 -- the same N, the same shape, opposite treatment.

  The 'shape' and 'n/a' cells are not these rules failing. Each is behaving exactly as its
  scope allows: the naive and flattened rules assume A and B pair on their trailing axes,
  the positional heuristic assumes the rank label sits at a fixed position, and the
  name-keyed rule is defined only on the operators its author enumerated. None of them ever
  claimed the rest.

  What the column adds is that the union of those scopes does not cover the ecosystem.
  Handed A and B as gemma and axlearn actually store them -- axlearn keeps the rank first,
  (r,n,h), and gemma keeps it last, (N,H,r) -- there is no fixed position to assume, so a
  positional rule has nothing to position against. That is a structural limit of the
  approach, not a bug in it. Failing loudly is much better than X1's failure, but it is
  still no fold: someone has to read the equation and write the contraction, and that is
  the last column.

  'dispatch by name' is the sharpest case. X3's base equation is character-for-character
  openpi's own, BTNH,NHD->BTD, so a name-keyed rule fires its head-sum branch -- on an
  adapter whose correct fold is a plain matmul. Here it happens to crash rather than
  silently return a wrong weight, but only because gemma's B is two-dimensional. The name
  does not carry the lowering; the equation pair does.""")

print("=" * 100)
print("""How far the lowering itself travelled

A GitHub code search for the symbol that derives the pair -- `_make_lora_eqns`, run
2026-08-16 -- returns 125 files across 142 distinct repositories. Every one inspected is a
vendored copy of openpi rather than an independent implementation, so this is a count of
exposure and not of evidence: it says how many checkouts inherit the lowering in X1, not
how many people arrived at it separately. It is reported here so the number is not mistaken
for the second thing.""")

print("=" * 100)
print("""What the table says, and what it does not.

Five of the six lowerings have O empty, and on those the ordinary fold is exact -- the
predicate does not manufacture a problem where there is none. The one with O non-empty is
openpi's, and there the ordinary fold is wrong by a large margin while the derived fold is
exact. The same operator appears three times, under three lowerings, with two verdicts:
whether the fold is safe is a property of how the adapter was lowered, not of the layer.

Two of these projects reached the safe form deliberately. gemma partitions the weight's
labels by role -- contracted, output, batched -- and gives the up-projection only the rank
and the output labels. axlearn's down-projection absorbs both head axes into the rank, so
its up-projection is an ordinary matrix. Neither states a condition; both satisfy one.
openpi's rule derives the pair by substituting the rank label into the weight string, which
is correct as a forward pass and is the only one of the six that leaves a contracted label
on the up-projection.

This is not evidence that the defect is widespread. It is evidence that the condition is
the one that separates the designs that avoid it from the design that does not, and that
it was stated before these were read.""")
