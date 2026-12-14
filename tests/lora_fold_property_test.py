"""Is the derived fold a rule, or a heuristic fitted to one operator?

Five adapters from one checkpoint is not an answer to that. Sweep the space the rule
claims to cover instead -- every equation openpi generates, ranks, head counts, alpha
separated from rank, both storage dtypes, many seeds -- and require the derived fold to
reproduce the runtime adapter every time. A rule that only works where it was found
will show up here.
"""
import itertools, sys, zlib
import numpy as np
sys.path.insert(0, "convert")
from convert_jax_to_pytorch_lora_merged import _letters_only, fold_delta
import openpi.models.lora as lora
import lora_axes
import re

EQNS = {
    "q_einsum":       ("BTD,NDH->BTNH",   lambda n, h, d: (n, d, h)),
    "kv_einsum":      ("BSD,2KDH->2BSKH", lambda n, h, d: (2, 1, d, h)),
    "qkv_einsum":     ("BSD,3KDH->3BSKH", lambda n, h, d: (3, 1, d, h)),
    "attn_vec":       ("BTNH,NHD->BTD",   lambda n, h, d: (n, h, d)),
    "ffn_gating":     ("BTD,GDF->GBTF",   lambda n, h, d: (2, d, h)),
    "ffn_linear":     ("BTF,FD->BTD",     lambda n, h, d: (h, d)),
}
RANKS = (1, 2, 4, 16, 32)
HEADS = (1, 2, 8)
DIMS = ((8, 12), (16, 32), (32, 16))
ALPHAS = (1.0, 0.5, 2.0, 16 / 32)
DTYPES = (np.float32, np.float16)

rows, fails = [], []
for (name, (eqn, wshape)), rank, nh, (d, h), alpha, dt in itertools.product(
        EQNS.items(), RANKS, HEADS, DIMS, ALPHAS, DTYPES):
    e = _letters_only(eqn)
    eqn_a, eqn_b = lora_axes.make_lora_eqns(e)
    lhs, rhs, _ = re.match("(.*),(.*)->(.*)", e).groups()
    W = wshape(nh, h, d)
    if len(W) != len(rhs):
        continue
    sizes = dict(zip(rhs, W))
    ax = lora.LoRAConfig(rank=rank).axes
    sa = list(W); sa[ax[1]] = rank
    sb = list(W); sb[ax[0]] = rank
    # zlib.crc32, not hash(): str hashing is salted per process (PYTHONHASHSEED), so
    # hash() gave every run different draws and a different worst-case error.
    seed = zlib.crc32(repr((name, rank, nh, d, h, alpha, dt.__name__)).encode()) & 0xFFFF
    rng = np.random.RandomState(seed)
    A = rng.standard_normal(sa).astype(dt).astype(np.float32)
    B = rng.standard_normal(sb).astype(dt).astype(np.float32)
    x = rng.standard_normal([sizes.get(c, 3) for c in lhs]).astype(dt).astype(np.float32)

    runtime = alpha * np.einsum(eqn_b, np.einsum(eqn_a, x, A), B)
    merged = np.einsum(e, x, fold_delta(e, A, B, alpha))
    rel = float(np.linalg.norm(runtime - merged) / max(np.linalg.norm(runtime), 1e-12))
    rows.append((name, rel))
    if not np.isfinite(rel) or rel > 1e-5:
        fails.append((name, eqn, rank, nh, d, h, alpha, dt.__name__, rel))

print(f"{len(rows)} configurations\n")
print(f"  {'operator':<14}{'cases':>8}{'orphan':>10}{'max rel':>12}{'mean rel':>12}")
for name, (eqn, _) in EQNS.items():
    r = [x for n, x in rows if n == name]
    if not r:
        continue
    o = sorted(lora_axes.orphan_axes(_letters_only(eqn)))
    print(f"  {name:<14}{len(r):>8}{str(o or '-'):>10}{max(r):>12.2e}{np.mean(r):>12.2e}")

print(f"\n  failures above 1e-5: {len(fails)}")
for f in fails[:10]:
    print(f"    {f}")

print("\n=== control: does the standard rule fail where the predicate says it will? ===")
for name, (eqn, wshape) in EQNS.items():
    e = _letters_only(eqn)
    eqn_a, eqn_b = lora_axes.make_lora_eqns(e)
    lhs, rhs, _ = re.match("(.*),(.*)->(.*)", e).groups()
    W = wshape(8, 32, 16)
    if len(W) != len(rhs):
        continue
    ax = (-2, -1); sa = list(W); sa[ax[1]] = 4; sb = list(W); sb[ax[0]] = 4
    rng = np.random.RandomState(7)
    A = rng.standard_normal(sa).astype(np.float32); B = rng.standard_normal(sb).astype(np.float32)
    x = rng.standard_normal([dict(zip(rhs, W)).get(c, 3) for c in lhs]).astype(np.float32)
    runtime = np.einsum(eqn_b, np.einsum(eqn_a, x, A), B)
    naive = np.einsum(e, x, np.matmul(A, B))
    rel = float(np.linalg.norm(runtime - naive) / max(np.linalg.norm(runtime), 1e-12))
    safe = lora_axes.standard_merge_safe(e)
    ok = (rel < 1e-5) == safe
    print(f"  {name:<14} standard_merge_safe={str(safe):<6} naive rel {rel:>9.2e}   "
          f"{'consistent' if ok else 'PREDICATE WRONG'}")
