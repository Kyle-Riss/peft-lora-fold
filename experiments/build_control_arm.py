"""Build the defective control arm from a corrected bundle and its checkpoint.

The paper's design is one checkpoint and several conversions, never separate training
runs: if the defective and corrected policies came from different runs, every difference
between them would be confounded with training noise. For E7 that arm exists because the
defective bundle happened to ship in August. For any other embodiment -- the E6 control,
or a re-run of the real-robot replication -- it has to be constructible on demand.

So construct it, and construct it the same way the defective converter would have: take
the base weight from the JAX checkpoint and add the ordinary per-head fold

    dW[n,h,d] = sum_l a[n,h,l] * b[n,l,d]          (the rule that drops the cross terms)

instead of the derived one

    dW[n,h,d] = sum_l a[n,h,l] * (sum_n' b[n',l,d])

in float32, and round once to the storage dtype. Recomputing from the checkpoint rather
than patching the corrected bundle matters: patching would round twice, and the residual
would then be a property of this script rather than of the fold.

This deliberately does not live in the converter. A production path that can be asked for
a broken bundle is one flag away from shipping one; the gate in
`convert_jax_to_pytorch_lora_merged.py` exists precisely to make that impossible.

    uv run experiments/build_control_arm.py \
        --checkpoint-dir checkpoints/pi05_magician_e6_lspeft/e6_2cam_lora_v23/19999 \
        --source .../19999_pytorch_derived --out .../19999_pytorch_ordinary
"""

from __future__ import annotations

import dataclasses
import pathlib
import shutil

import numpy as np
import safetensors.torch
import torch
import tyro

import openpi.models.model

_PREFIX = "paligemma_with_expert.gemma_expert.model.layers"


@dataclasses.dataclass
class Args:
    checkpoint_dir: pathlib.Path
    source: pathlib.Path
    """A bundle converted with the derived rule. Everything but o_proj is copied from it."""
    out: pathlib.Path
    force: bool = False


def main(args: Args) -> None:
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists; pass --force to overwrite")
    params = openpi.models.model.restore_params(
        f"{args.checkpoint_dir}/params/", restore_type=np.ndarray, dtype="float32")
    from flax.nnx import traversals
    flat = traversals.flatten_mapping(params["PaliGemma"], sep="/")
    suffix = "/value" if any(k.endswith("/value") for k in flat) else ""
    W = np.asarray(flat[f"llm/layers/attn/attn_vec_einsum_1/w{suffix}"], np.float32)
    A = np.asarray(flat[f"llm/layers/attn/attn_vec_einsum_1/lora_a{suffix}"], np.float32)
    B = np.asarray(flat[f"llm/layers/attn/attn_vec_einsum_1/lora_b{suffix}"], np.float32)

    dW_ordinary = np.einsum("lnhr,lnrd->lnhd", A, B)
    dW_derived = np.einsum("lnhr,lrd->lnhd", A, B.sum(axis=1))
    print(f"layers {W.shape[0]}  |dW_ord|/|W| = "
          f"{np.linalg.norm(dW_ordinary) / np.linalg.norm(W):.4f}   "
          f"|dW_der|/|W| = {np.linalg.norm(dW_derived) / np.linalg.norm(W):.4f}   "
          f"|ord-der|/|der| = "
          f"{np.linalg.norm(dW_ordinary - dW_derived) / np.linalg.norm(dW_derived):.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    for item in args.source.iterdir():
        dst = args.out / item.name
        if item.name == "model.safetensors":
            continue
        (shutil.copytree if item.is_dir() else shutil.copy2)(item, dst, dirs_exist_ok=True) \
            if item.is_dir() else shutil.copy2(item, dst)

    tensors = safetensors.torch.load_file(args.source / "model.safetensors")
    n_heads, head_dim, hidden = W.shape[1], W.shape[2], W.shape[3]
    changed = 0
    for i in range(W.shape[0]):
        key = f"{_PREFIX}.{i}.self_attn.o_proj.weight"
        merged = (W[i] + dW_ordinary[i]).reshape(n_heads * head_dim, hidden).transpose(1, 0)
        want = tensors[key]
        new = torch.from_numpy(np.ascontiguousarray(merged)).to(want.dtype)
        if new.shape != want.shape:
            raise ValueError(f"{key}: built {tuple(new.shape)} but bundle has {tuple(want.shape)}")
        tensors[key] = new
        changed += 1

    safetensors.torch.save_file(tensors, str(args.out / "model.safetensors"), metadata={
        "attn_vec_merge": "ordinary",
        "lora_fold_rule": "ordinary per-head W + A@B -- DEFECTIVE, control arm only",
        "converter": "experiments/build_control_arm.py",
        "source_bundle": str(args.source),
    })
    print(f"rewrote {changed} o_proj tensors -> {args.out}")
    print("This bundle is the defective control arm. Do not serve it.")


if __name__ == "__main__":
    main(tyro.cli(Args))
