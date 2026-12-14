"""Is the ordinary fold's relative error 1 - 1/N, or sqrt(1 - 1/N)?

Reproduce:
    cd <training repository>
    uv run python experiments/check_theorem1d.py

Derivation under Theorem 1(d)'s assumption -- B's head slices b[n] independent, zero mean,
equal variance sigma^2:

    runtime / derived    Delta_der[n] = a[n] @ sum_m b[m]          (exact)
    ordinary             Delta_ord[n] = a[n] @ b[n]
    difference           Delta_ord[n] - Delta_der[n] = -a[n] @ sum_{m != n} b[m]

The cross terms vanish in expectation, so only the variances add:

    E|| a[n] @ sum_{m != n} b[m] ||^2  =  (N - 1) * c
    E|| a[n] @ sum_m       b[m] ||^2  =       N   * c

    => SQUARED relative error  ->  (N - 1) / N  =  1 - 1/N
    =>         relative error  ->  sqrt(1 - 1/N)

For N = 8 that is sqrt(0.875) = 0.9354, not 0.875. The two differ because the relative
error is a ratio of norms, not of squared norms. The same assumption gives

    preserved = <Delta_ord, Delta_der> / <Delta_der, Delta_der> -> 1/N

and the three are consistent: ||Dord||^2/||Dder||^2 - 2*preserved + 1 = 1/N - 2/N + 1 = 1 - 1/N.
"""

import numpy as np

N_SEEDS = 200
H, D, L = 64, 128, 16            # head_dim, width, rank -- shape only, values are random


def one_draw(rng, n_heads, bt=(4, 8)):
    a = rng.standard_normal((n_heads, H, L)).astype(np.float64)
    b = rng.standard_normal((n_heads, L, D)).astype(np.float64)
    x = rng.standard_normal((*bt, n_heads, H)).astype(np.float64)

    d_der = np.einsum("NHL,LD->NHD", a, b.sum(axis=0))
    d_ord = np.einsum("NHL,NLD->NHD", a, b)

    ref = np.einsum("BTNH,NHD->BTD", x, d_der)
    got = np.einsum("BTNH,NHD->BTD", x, d_ord)

    rel_out = np.linalg.norm(ref - got) / np.linalg.norm(ref)          # operator level
    rel_w = np.linalg.norm(d_ord - d_der) / np.linalg.norm(d_der)      # weight level
    preserved = float(np.vdot(d_ord, d_der) / np.vdot(d_der, d_der))
    return rel_out, rel_w, preserved


def main():
    print(__doc__.split("Reproduce:")[0].strip())
    print()
    print(f"{'N':>4}{'1-1/N':>10}{'sqrt(1-1/N)':>14}"
          f"{'rel (output)':>16}{'rel (weight)':>16}{'preserved':>12}{'1/N':>8}")
    print("-" * 80)
    for n_heads in (2, 4, 8, 12, 16, 32):
        ro, rw, pr = [], [], []
        for s in range(N_SEEDS):
            rng = np.random.RandomState(1000 + s)
            a, b, c = one_draw(rng, n_heads)
            ro.append(a); rw.append(b); pr.append(c)
        print(f"{n_heads:>4}{1 - 1/n_heads:>10.4f}{np.sqrt(1 - 1/n_heads):>14.4f}"
              f"{np.mean(ro):>10.4f}+-{np.std(ro):<5.4f}"
              f"{np.mean(rw):>10.4f}+-{np.std(rw):<5.4f}"
              f"{np.mean(pr):>12.4f}{1/n_heads:>8.4f}")

    print()
    print("verdict")
    print("-------")
    n = 8
    print(f"  N = 8 (pi0.5 action expert)")
    print(f"    1 - 1/N          = {1 - 1/n:.4f}   <- the SQUARED relative error, and 1 - preserved")
    print(f"    sqrt(1 - 1/N)    = {np.sqrt(1 - 1/n):.4f}   <- the relative error itself")
    print()
    print("  Measured on the real E7 adapters (18 expert layers, operator level,")
    print("  adapter-relative):  min 0.88855  median 0.90017  max 0.92508")
    print(f"    vs i.i.d. prediction {np.sqrt(1 - 1/n):.4f} -- real weights sit about 3.8% below,")
    print("    because a[n] and b[n] are trained, not independent draws.")
    print()
    print("  ICCR VI-F: \"close to 1 - 1/N = 0.875\"")
    print("    If that sentence describes the RELATIVE ERROR  -> WRONG, should be sqrt(1-1/N) = 0.935")
    print("    If it describes 1 - preserved, or the squared relative error -> CORRECT at 0.875")
    print("    Measured relative error is 0.900, which matches NEITHER exactly; quote the")
    print("    measurement and give the i.i.d. value as the limit, not as the observed number.")


if __name__ == "__main__":
    main()
