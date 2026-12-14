"""S1 -- adapter loss (defect type a), reproduced dynamically rather than read off the source.

Reproduce (CPU; a GPU training run may be using the card):
    cd <training repository>
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= taskset -c 0-11 \
        uv run python experiments/s1_adapter_drop_dynamic.py

Ten of the thirteen public conversion scripts never mention LoRA. That was established by
reading them. This script runs the representative of those ten -- upstream openpi's
`examples/convert_jax_model_to_pytorch.py`, unmodified, at commit c7bb32e -- on a real
LoRA checkpoint and measures what comes out.

Predictions were registered in server_out/S1_preregistration.md before any of this ran.

Arms, all from the same JAX checkpoint (xarm6_grounded_v1 / 19999):
    runtime   xarm6_bundle_v1_fixed     adapter still in the graph -- the parity reference
    ordinary  xarm6_bundle_v1           per-head fold (defect type b)
    derived   xarm6_bundle_v1_merged    head-summed fold (correct)
    dropped   xarm6_bundle_v1_dropped   upstream converter, unmodified (defect type a)
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
pass  # supplementary/ is on sys.path via _paths

DROPPED = (ARCHIVE / "xarm6_bundle_v1_dropped")
RUNTIME = (WORK / "xarm6_bundle_v1_fixed")
JAX_CKPT = (ARCHIVE / "xarm6_archive_jax_checkpoints/pi05_xarm6_grounded_lora/xarm6_grounded_v1/19999")
OUT = (WORK / "server_out/adapter_drop_dynamic.json")

CONFIG_NAME = "pi05_xarm6_grounded_lora"
PREFIX = "paligemma_with_expert.gemma_expert.model.layers"
EQN = "BTNH,NHD->BTD"
N_HEADS, HEAD_DIM, WIDTH = 8, 256, 1024
RANK, ALPHA = 16, 16.0
SCALING = ALPHA / RANK
GATE_TOL, GATE_SEED = 1e-5, 0


def header(path: Path) -> dict:
    with (path / "model.safetensors").open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def read(path: Path, h: dict, key: str) -> np.ndarray:
    with (path / "model.safetensors").open("rb") as f:
        off = 8 + struct.unpack("<Q", f.read(8))[0] if False else None
    with (path / "model.safetensors").open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        base = 8 + n
        spec = h[key]
        s, e = spec["data_offsets"]
        f.seek(base + s)
        raw = f.read(e - s)
    if spec["dtype"] == "BF16":
        arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    elif spec["dtype"] == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    else:
        raise ValueError(f"{key}: {spec['dtype']}")
    return arr.reshape(spec["shape"])


def jax_lora_params() -> dict:
    """What the JAX checkpoint actually carries, so the drop is counted at the source."""
    import orbax.checkpoint as ocp

    meta = ocp.PyTreeCheckpointer().metadata(JAX_CKPT / "params")

    def walk(t, pre=""):
        out = []
        if hasattr(t, "items"):
            for k, v in t.items():
                out += walk(v, f"{pre}/{k}")
        else:
            out.append((pre, tuple(getattr(t, "shape", ()) or ())))
        return out

    rows = walk(meta)
    lora = [(p, s) for p, s in rows if "lora" in p.lower()]
    return {"total": len(rows), "lora": lora}


def key_diff() -> dict:
    hd, hr = header(DROPPED), header(RUNTIME)
    kd, kr = set(hd), set(hr)
    missing = sorted(kr - kd)
    unexpected = sorted(kd - kr)
    shape_mismatch = [k for k in (kd & kr) if hd[k]["shape"] != hr[k]["shape"]]
    return {
        "n_tensors_dropped": len(kd), "n_tensors_runtime": len(kr),
        "missing_count": len(missing), "unexpected_count": len(unexpected),
        "missing_lora_count": sum("lora" in k.lower() for k in missing),
        "missing": missing, "unexpected": unexpected,
        "shape_mismatch": shape_mismatch,
    }


def load_state_dict_report() -> dict:
    """The authoritative strict=False report, from the model the deployment instantiates."""
    import safetensors.torch
    import torch

    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
    import openpi.training.config as _config

    cfg = _config.get_config(CONFIG_NAME)
    model = pi0_pytorch.PI0Pytorch(cfg.model)
    sd = safetensors.torch.load_file(str(DROPPED / "model.safetensors"))
    res = model.load_state_dict(sd, strict=False)
    missing = list(res.missing_keys)
    unexpected = list(res.unexpected_keys)
    del model, sd
    import gc

    gc.collect()
    return {
        "config_name": CONFIG_NAME,
        "model_class": "openpi.models_pytorch.pi0_pytorch.PI0Pytorch",
        "missing_count": len(missing), "unexpected_count": len(unexpected),
        "missing_lora_count": sum("lora" in k.lower() for k in missing),
        "missing_keys": missing, "unexpected_keys": unexpected,
    }


def gate() -> dict:
    """assert_merge_parity on the dropped artifact: runtime adapter vs its merged weight."""
    hd, hr = header(DROPPED), header(RUNTIME)
    depth = 1 + max(int(m.group(1)) for k in hr
                    if (m := re.match(rf"{re.escape(PREFIX)}\.(\d+)\.self_attn\.o_lora_a$", k)))
    rows = []
    identical = 0
    for i in range(depth):
        b = f"{PREFIX}.{i}.self_attn"
        w_drop = read(DROPPED, hd, f"{b}.o_proj.weight")
        w_run = read(RUNTIME, hr, f"{b}.o_proj.weight")
        identical += int(np.array_equal(w_drop, w_run))
        a = read(RUNTIME, hr, f"{b}.o_lora_a").astype(np.float64)
        bb = read(RUNTIME, hr, f"{b}.o_lora_b").astype(np.float64)

        rng = np.random.RandomState(GATE_SEED)
        x = rng.standard_normal((2, 2, N_HEADS, HEAD_DIM))
        d_der = SCALING * np.einsum("NHL,LD->NHD", a, bb.sum(axis=0))
        y_rt = np.einsum(EQN, x, d_der)                      # runtime adapter output
        y_got = np.zeros_like(y_rt)                          # dropped: no adapter at all
        w = w_drop.T.reshape(N_HEADS, HEAD_DIM, WIDTH).astype(np.float64)
        y_base = np.einsum(EQN, x, w)
        rows.append({
            "layer": i,
            "rel_adapter": float(np.linalg.norm(y_got - y_rt) / np.linalg.norm(y_rt)),
            "rel_output": float(np.linalg.norm(y_got - y_rt) / np.linalg.norm(y_base + y_rt)),
            "preserved": 0.0,
        })
    v = np.array([r["rel_adapter"] for r in rows])
    o = np.array([r["rel_output"] for r in rows])
    worst = float(v.max())
    return {
        "depth": depth,
        "o_proj_bitwise_identical_to_runtime_base": f"{identical}/{depth}",
        "rel_adapter": {"min": float(v.min()), "median": float(np.median(v)), "worst": worst},
        "rel_output": {"min": float(o.min()), "median": float(np.median(o)), "worst": float(o.max())},
        "worst_over_tol": worst / GATE_TOL,
        "gate": "PASS" if worst <= GATE_TOL else "ABORT",
        "per_layer": rows,
    }


def main():
    print(__doc__.split("Reproduce")[0].strip())
    print()

    print("(a) upstream converter, unmodified -- did it finish?")
    ok = (DROPPED / "model.safetensors").exists()
    print(f"    artifact present: {ok}   config: {json.loads((DROPPED/'config.json').read_text())}")
    print()

    print("(b1) what the JAX checkpoint carries")
    jx = jax_lora_params()
    print(f"    {jx['total']} params, of which {len(jx['lora'])} are LoRA")
    for p, s in jx["lora"][:4]:
        print(f"      {p}  {s}")
    if len(jx["lora"]) > 4:
        print(f"      ... ({len(jx['lora'])} total)")
    print()

    print("(b2) tensor key diff, converted artifact vs runtime arm")
    kd = key_diff()
    print(f"    dropped {kd['n_tensors_dropped']} tensors, runtime {kd['n_tensors_runtime']}")
    print(f"    missing {kd['missing_count']} (LoRA {kd['missing_lora_count']}), "
          f"unexpected {kd['unexpected_count']}, shape mismatches {len(kd['shape_mismatch'])}")
    print()

    print("(b3) load_state_dict(strict=False) on the deployed model")
    ls = load_state_dict_report()
    print(f"    missing {ls['missing_count']} (LoRA {ls['missing_lora_count']}), "
          f"unexpected {ls['unexpected_count']}")
    for k in ls["missing_keys"][:4]:
        print(f"      missing: {k}")
    print()

    print("(c) gate on the converted artifact")
    g = gate()
    print(f"    o_proj identical to runtime base: {g['o_proj_bitwise_identical_to_runtime_base']} "
          f"(adapter was not folded in anywhere)")
    ra = g["rel_adapter"]
    print(f"    rel (adapter)  min {ra['min']:.6f}  median {ra['median']:.6f}  worst {ra['worst']:.6f}")
    print(f"    {g['worst_over_tol']:,.0f}x tol  ->  {g['gate']}")
    ro = g["rel_output"]
    print(f"    rel (output)   min {ro['min']:.5f}  median {ro['median']:.5f}  worst {ro['worst']:.5f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "converter": {"script": "examples/convert_jax_model_to_pytorch.py",
                      "commit": "c7bb32ef087361ffef6453ce14ba86307856d5fb",
                      "modified": False, "mentions_lora": 0,
                      "completed_without_error": bool(ok),
                      "output_config": json.loads((DROPPED / "config.json").read_text())},
        "jax_checkpoint": {"path": str(JAX_CKPT), "n_params": jx["total"],
                           "lora_params": [{"path": p, "shape": list(s)} for p, s in jx["lora"]]},
        "key_diff": kd, "load_state_dict": ls, "gate": g,
        "constants": {"gate_tol": GATE_TOL, "gate_seed": GATE_SEED, "scaling": SCALING,
                      "n_heads": N_HEADS, "head_dim": HEAD_DIM, "width": WIDTH},
    }, indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
