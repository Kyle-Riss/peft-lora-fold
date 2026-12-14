"""Probe the parity gate with the activations the model actually produces.

The sensitivity sweep in `measure_gate_sensitivity.py` draws its probes from synthetic
families -- normal, uniform, Cauchy, sparse, single-head, rescaled. That answers "does
the verdict depend on the input distribution" only for distributions we invented. The
reviewer asked about *input activations*, and real attention outputs are not drawn from
any of those: they are correlated across heads, low in effective rank, and skewed per
token. If a real activation were the one direction that hides the defect, every synthetic
family would still look fine.

So run the model. Load the runtime arm (adapters still in the graph, i.e. the correct
computation), hook the input of every expert `o_proj` -- that tensor IS the `BTNH` operand
of `attn_vec_einsum_1` -- and replay real frames from the training corpus through the full
denoising loop. Then score those activations with exactly the functions the synthetic rows
used, so the new row is comparable rather than merely adjacent.

Writes `xarm6_real_activations.json`; `measure_gate_sensitivity.py`'s output is merged with it
by `merge_real_row.py`.
"""
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import argparse
import gc
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "onnx"))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import jax  # noqa: E402
import openpi.models.model as _model  # noqa: E402
import openpi.policies.policy_config as _policy_config  # noqa: E402

import _arms  # noqa: E402
from measure_gate_sensitivity import (EQN, HEAD_DIM, N_HEADS, delta_derived,  # noqa: E402
                                      delta_ordinary, load_layers, rel, runtime_out)

OUT = (WORK / "xarm6_real_activations.json")
PREFIX = "paligemma_with_expert.gemma_expert.model.layers"


def pick_frames(dataset: Path, n_frames: int, seed: int = 0):
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"]
             for l in (dataset / "meta/tasks.jsonl").open(encoding="utf-8")}
    eps = sorted((dataset / "data").rglob("episode_*.parquet"))
    rng = np.random.RandomState(seed)
    rows = []
    for e in rng.choice(len(eps), size=min(n_frames, len(eps)), replace=False):
        df = pd.read_parquet(eps[e])
        rows.append(df.iloc[int(rng.randint(0, max(len(df) - 16, 1)))])
    return rows, tasks


def raw_obs(row, tasks, label_image: bool):
    def png(cell):
        return np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"), np.uint8)

    d = {"observation/exterior_image_1_left": png(row["exterior_image_1_left"]),
         "observation/exterior_image_2_left": png(row["exterior_image_2_left"])}
    if label_image:
        d["observation/label_image"] = png(row["label_image"])
    d["observation/state"] = np.asarray(row["state"], np.float32)
    d["prompt"] = tasks[int(row["task_index"])]
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    arm = _arms.ARMS["e7"]
    assert arm.runtime_bundle is not None, "runtime 번들이 없으면 어댑터가 접혀 있어 기준이 안 된다"
    rows, tasks = pick_frames(arm.dataset, args.frames)
    print(f"arm={arm.name}  frames={len(rows)}  steps={args.num_steps}  device={args.device}",
          flush=True)

    import dataclasses
    cfg = dataclasses.replace(arm.config(), model=dataclasses.replace(
        arm.config().model, attn_vec_lora_runtime=True))
    pol = _policy_config.create_trained_policy(cfg, arm.runtime_bundle)
    tf_in = pol._input_transform                                     # noqa: SLF001
    mm = pol._model.to(args.device).eval()                           # noqa: SLF001

    # One bucket per expert layer. The pre-hook's input is the concatenated head output,
    # which is the operand attn_vec contracts -- reshape (B,T,N*H) -> (B,T,N,H).
    captured: dict[int, list[np.ndarray]] = {}
    handles = []

    def make_hook(idx: int):
        def hook(_module, inputs):
            x = inputs[0].detach().to(torch.float32).cpu().numpy()
            captured.setdefault(idx, []).append(
                x.reshape(*x.shape[:-1], N_HEADS, HEAD_DIM))
        return hook

    depth = 0
    for name, mod in mm.named_modules():
        if name.startswith(PREFIX) and name.endswith(".self_attn.o_proj"):
            idx = int(name[len(PREFIX) + 1:].split(".")[0])
            handles.append(mod.register_forward_pre_hook(make_hook(idx)))
            depth = max(depth, idx + 1)
    assert depth, "expert o_proj 를 하나도 못 찾았다 — 경로 접두사를 확인할 것"
    print(f"  hooked {len(handles)} expert o_proj modules (depth {depth})", flush=True)

    noise = [np.random.RandomState(1000 + k).standard_normal(
        (cfg.model.action_horizon, cfg.model.action_dim)).astype(np.float32)
        for k in range(len(rows))]

    for k, row in enumerate(rows):
        inp = tf_in(dict(raw_obs(row, tasks, arm.label_image)))
        # The model is on `device`; the observation must follow it or the first conv
        # fails with a CPU/CUDA type mismatch.
        obs = _model.Observation.from_dict(jax.tree.map(
            lambda x: torch.from_numpy(np.asarray(x))[None, ...].to(args.device), inp))
        with torch.no_grad():
            mm.sample_actions(args.device, obs,
                              noise=torch.from_numpy(noise[k])[None, ...].float()
                              .to(args.device),
                              num_steps=args.num_steps)
        print(f"  frame {k + 1}/{len(rows)}", flush=True)

    for h in handles:
        h.remove()
    del pol, mm
    gc.collect()
    torch.cuda.empty_cache() if args.device.startswith("cuda") else None

    n_calls = sum(len(v) for v in captured.values())
    print(f"  captured {n_calls} activations across {len(captured)} layers", flush=True)

    # Score with the same functions the synthetic rows used.
    layers, _ = load_layers()
    e_ord, e_der, per_layer = [], [], []
    for i, L in enumerate(layers):
        if i not in captured:
            continue
        d_der, d_ord = delta_derived(L["a"], L["b"]), delta_ordinary(L["a"], L["b"])
        lo, ld = [], []
        for x in captured[i]:
            x = np.ascontiguousarray(x, dtype=np.float32)
            ref = runtime_out(x, L["a"], L["b"])
            if not np.isfinite(ref).all() or np.linalg.norm(ref) == 0:
                continue
            lo.append(rel(ref, np.einsum(EQN, x, d_ord)))
            ld.append(rel(ref, np.einsum(EQN, x, d_der)))
        e_ord += lo
        e_der += ld
        per_layer.append({"layer": i, "n": len(lo),
                          "ordinary_min": float(np.min(lo)),
                          "ordinary_med": float(np.median(lo)),
                          "ordinary_max": float(np.max(lo)),
                          "derived_max": float(np.max(ld))})

    o, d = np.array(e_ord), np.array(e_der)
    payload = {
        "source": "real activations from the E7 corpus, captured at every expert o_proj",
        "arm": arm.name, "bundle": str(arm.runtime_bundle), "dataset": str(arm.dataset),
        "frames": len(rows), "num_steps": args.num_steps, "depth": depth,
        "n": int(o.size),
        "ordinary_min": float(o.min()), "ordinary_med": float(np.median(o)),
        "ordinary_max": float(o.max()),
        "derived_max": float(d.max()), "derived_med": float(np.median(d)),
        "per_layer": per_layer,
    }
    OUT.write_text(json.dumps(payload, indent=2))

    print(f"\n  real activations  n={o.size}")
    print(f"    ordinary  min {o.min():.4f}  median {np.median(o):.4f}  max {o.max():.4f}")
    print(f"    derived   max {d.max():.3e}  median {np.median(d):.3e}")
    print(f"  → {OUT}")


if __name__ == "__main__":
    main()
