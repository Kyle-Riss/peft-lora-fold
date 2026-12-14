"""Does the fold defect reproduce on checkpoints it was not discovered on?

Causality is already closed by the one-checkpoint / two-conversion comparison. This asks
the other question a reader asks next: was the discovery checkpoint unusual? The defect is
a property of the equation, so it should appear in every independently trained checkpoint
whose `attn_vec` adapter carries the orphan head axis -- and its magnitude should not be a
constant, since it depends on how the trained B varies across heads.

Measured at the weight level, from the JAX parameters, so no bundle has to be built:

    ordinary   dW[l,n,h,d] = sum_r a[l,n,h,r] * b[l,n,r,d]
    derived    dW[l,n,h,d] = sum_r a[l,n,h,r] * (sum_n' b[l,n',r,d])

`preserved` is the projection of the ordinary update onto the derived one,
<ord, der> / ||der||^2 -- the fraction of the adapter's actual contribution that the
ordinary rule keeps. `cos` is their direction agreement. Both are computed in float64 from
float32 parameters, so the numbers are properties of the fold and not of storage.

    uv run experiments/measure_fold_across_checkpoints.py --out $PLF_WORK/fold_across.json
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import dataclasses
import datetime
import json
import pathlib
import subprocess

import numpy as np
import tyro

import openpi.models.model

CHECKPOINTS: dict[str, str] = {
    "xarm6_grounded_v1 (discovery)": "checkpoints/pi05_xarm6_grounded_lora/xarm6_grounded_v1/19999",
    "xarm6_grounded_v2": "checkpoints/pi05_xarm6_grounded_v2_lora/xarm6_grounded_v2/19999",
    "e6_v23 (control)": "checkpoints/pi05_magician_e6_lspeft/e6_2cam_lora_v23/19999",
    "e6_v34_rangefloor": "checkpoints/pi05_e6_v34_rangefloor/e6_2cam_lora_v34/19999",
    "e6_v35_lossweight": "checkpoints/pi05_e6_v35_lossweight/e6_2cam_lora_v35/19999",
    "e6_v36_zscore": "checkpoints/pi05_e6_v36_zscore/e6_2cam_lora_v36/19999",
    "e6_v40_holdout_base": "checkpoints/pi05_e6_v40_holdout_base/e6_holdout_v40/19999",
    "e6_v43_holdout_taskmetric": "checkpoints/pi05_e6_v43_holdout_taskmetric/e6_holdout_v43/19999",
    "e6_v44_valcurve": "checkpoints/pi05_e6_v44_valcurve/e6_valcurve_v44/19999",
}

_LORA_A = "PaliGemma/llm/layers/attn/attn_vec_einsum_1/lora_a"
_LORA_B = "PaliGemma/llm/layers/attn/attn_vec_einsum_1/lora_b"
_BASE = "PaliGemma/llm/layers/attn/attn_vec_einsum_1/w"


def _synthetic(seed: int = 0) -> dict:
    """Is `preserved` a property of these checkpoints, or of the orphan axis itself?

    Under head exchangeability the ordinary fold keeps the diagonal term of an N x N sum
    and drops the rest, so it recovers 1/N of the adapter's contribution regardless of
    what the adapter learned. Checked here against random adapters: swept over N, over
    correlation between heads, and over unequal head magnitudes -- the last is the only
    thing that moves it, which is why the measured value is reported per checkpoint rather
    than asserted from N alone.
    """
    rng = np.random.default_rng(seed)

    def one(n, corr=0.0, spread=0.0, h=256, d=1024, r=16):
        a = rng.standard_normal((n, h, r))
        shared = rng.standard_normal((r, d))
        b = np.sqrt(1 - corr) * rng.standard_normal((n, r, d)) + np.sqrt(corr) * shared
        if spread:
            b *= np.exp(spread * rng.standard_normal((n, 1, 1)))
            a *= np.exp(spread * rng.standard_normal((n, 1, 1)))
        o = np.einsum("nhr,nrd->nhd", a, b)
        w = np.einsum("nhr,rd->nhd", a, b.sum(0))
        return float(o.ravel() @ w.ravel() / np.linalg.norm(w) ** 2)

    return {
        "vary_N": {str(n): one(n) for n in (2, 4, 8, 16, 32)},
        "reciprocal_N": {str(n): 1 / n for n in (2, 4, 8, 16, 32)},
        "vary_head_correlation_N8": {str(c): one(8, corr=c) for c in (0.0, 0.2, 0.5, 0.9)},
        "vary_head_magnitude_N8": {str(s): one(8, spread=s) for s in (0.0, 0.5, 1.0, 2.0)},
    }


@dataclasses.dataclass
class Args:
    out: pathlib.Path
    checkpoints: dict[str, str] = dataclasses.field(default_factory=lambda: CHECKPOINTS)


def _get(tree: dict, path: str):
    node = tree
    for part in path.split("/"):
        if part not in node:
            return None
        node = node[part]
    return node


def _folds(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """a (L, N, H, R), b (L, N, R, D) -> ordinary and derived updates, both (L, N, H, D)."""
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    ordinary = np.einsum("lnhr,lnrd->lnhd", a64, b64)
    derived = np.einsum("lnhr,lrd->lnhd", a64, b64.sum(axis=1))
    return ordinary, derived


def _stats(ordinary: np.ndarray, derived: np.ndarray, base: np.ndarray | None) -> dict:
    o, d = ordinary.ravel(), derived.ravel()
    nd = float(np.linalg.norm(d))
    out = {
        "preserved": float(o @ d / nd**2),
        "cos": float(o @ d / max(np.linalg.norm(o) * nd, 1e-300)),
        "norm_ratio": float(np.linalg.norm(o) / nd),
        "rel_error": float(np.linalg.norm(o - d) / nd),
    }
    if base is not None:
        nb = float(np.linalg.norm(base.astype(np.float64)))
        out["adapter_effect"] = nd / nb  # how much the adapter moves the base weight
        out["weight_rel_error"] = float(np.linalg.norm(o - d) / nb)
    # per-layer spread of `preserved`, to show it is not a single constant
    per = [float(ol.ravel() @ dl.ravel() / max(np.linalg.norm(dl) ** 2, 1e-300))
           for ol, dl in zip(ordinary, derived, strict=True)]
    out["preserved_per_layer_min"] = min(per)
    out["preserved_per_layer_max"] = max(per)
    return out


def main(args: Args) -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rows = []
    for name, path in args.checkpoints.items():
        try:
            params = openpi.models.model.restore_params(f"{path}/params/", restore_type=np.ndarray,
                                                        dtype="float32")
        except Exception as exc:  # noqa: BLE001 - a missing checkpoint must not stop the sweep
            rows.append({"checkpoint": name, "path": path, "error": f"{type(exc).__name__}: {exc}"})
            print(f"{name:28} SKIP {type(exc).__name__}", flush=True)
            continue
        a, b = _get(params, _LORA_A), _get(params, _LORA_B)
        if a is None or b is None:
            rows.append({"checkpoint": name, "path": path, "error": "no attn_vec lora"})
            print(f"{name:28} SKIP no attn_vec lora", flush=True)
            continue
        row = {"checkpoint": name, "path": path, "shape_a": list(a.shape), "shape_b": list(b.shape),
               "heads": int(a.shape[1]), "rank": int(a.shape[3]),
               **_stats(*_folds(a, b), _get(params, _BASE))}
        rows.append(row)
        print(f"{name:28} preserved {row['preserved']:6.1%}  cos {row['cos']:.3f}  "
              f"rel_err {row['rel_error']:.3f}  per-layer [{row['preserved_per_layer_min']:.1%},"
              f"{row['preserved_per_layer_max']:.1%}]", flush=True)
        del params

    ok = [r for r in rows if "preserved" in r]
    summary = {
        "n_checkpoints": len(ok),
        "preserved_min": min(r["preserved"] for r in ok),
        "preserved_max": max(r["preserved"] for r in ok),
        "preserved_mean": float(np.mean([r["preserved"] for r in ok])),
        "all_below_one": all(r["preserved"] < 1.0 for r in ok),
    } if ok else {}
    args.out.write_text(json.dumps({
        "conditions": {
            "measured_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "boundary": "1 -- numerical parity, evaluated at the weight",
            "hardware_tag": "[R] RTX A5000 (conversion and numerical validation only)",
            "script": "experiments/measure_fold_across_checkpoints.py",
            "commit": commit,
            "dtype": "parameters restored as float32, contractions accumulated in float64",
            "operator": "PaliGemma/llm/layers/attn/attn_vec_einsum_1 (BTNH,NHD->BTD)",
            "note": "Independent reproduction only. Causality is established by the "
                    "one-checkpoint / two-conversion comparison, not by this sweep.",
        },
        "summary": summary,
        "synthetic_1_over_N": _synthetic(),
        "rows": rows,
    }, indent=1))
    if ok:
        print(f"\n{len(ok)} checkpoints  preserved {summary['preserved_min']:.1%}"
              f" .. {summary['preserved_max']:.1%}  (mean {summary['preserved_mean']:.1%})")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
