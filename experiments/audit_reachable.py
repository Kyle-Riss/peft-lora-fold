"""Boundary (2): does every tensor we ship reach the forward pass?

The other boundaries ask whether the weights are *right*. This one asks whether they are
*used*, which no structural check covers. Keys, shapes and dtypes all agree between a
bundle that ships a tensor and one that does not need it, so strict loading is silent.

It is not a hypothetical. The action expert is built as ``GemmaForCausalLM(config=...)``,
which attaches an ``lm_head`` of shape (vocab, width). pi0 never calls it -- the expert is
entered through ``gemma_expert.model.forward(...)`` -- so the head is 526 MB of weight that
is randomly re-initialised on every conversion and shipped to a robot with 9.3 GB free.
Nobody wrote that bug; it is what the stock constructor does. That is the point: this
boundary catches defaults, not mistakes.

Reachability cannot be decided by reading the module tree, because what makes ``lm_head``
dead is which forward the caller invokes, not where the parameter hangs. So run the real
serving path once and record which modules were entered.

    uv run experiments/audit_reachable.py --bundle $PLF_WORK/xarm6_bundle_v1_merged
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import dataclasses
import glob
import io
import json
import pathlib

import numpy as np
import pandas as pd
import torch
import tyro
from PIL import Image

import openpi.policies.policy_config as _policy_config
import openpi.training.config as _config


@dataclasses.dataclass
class Args:
    bundle: pathlib.Path
    config_name: str = "pi05_xarm6_grounded_lora"
    repo_id: str = "local/xarm6_books_v4"
    runtime: bool = False
    """Set for a bundle that keeps the attn_vec adapter in the graph (the 884-tensor arm)."""
    fail_on_unreached: bool = False
    """Exit non-zero if anything shipped is never entered. Off by default: the finding is
    worth reporting even when shipping it anyway is the deliberate choice."""


def _one_observation(repo_id: str) -> dict:
    root = pathlib.Path.home() / ".cache/huggingface/lerobot" / repo_id
    tasks = [json.loads(line)["task"] for line in open(root / "meta/tasks.jsonl")]
    frame = pd.read_parquet(sorted(glob.glob(str(root / "data/*/*.parquet")))[0]).iloc[0]
    dec = lambda cell: np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))  # noqa: E731
    return {
        "observation/exterior_image_1_left": dec(frame["exterior_image_1_left"]),
        "observation/exterior_image_2_left": dec(frame["exterior_image_2_left"]),
        "observation/label_image": dec(frame["label_image"]),
        "observation/state": np.asarray(frame["state"], np.float32),
        "prompt": tasks[int(frame["task_index"])],
    }


def main(args: Args) -> None:
    base = _config.get_config(args.config_name)
    cfg = dataclasses.replace(base, model=dataclasses.replace(
        base.model, attn_vec_lora_runtime=args.runtime, pytorch_compile_mode=None))
    policy = _policy_config.create_trained_policy(cfg, args.bundle)
    module = policy._model  # noqa: SLF001

    entered: set[str] = set()
    handles = [m.register_forward_hook(lambda mod, i, o, n=name: entered.add(n))
               for name, m in module.named_modules()]

    noise = np.random.RandomState(0).standard_normal(
        (cfg.model.action_horizon, cfg.model.action_dim)).astype(np.float32)
    with torch.no_grad():
        policy.infer(_one_observation(args.repo_id), noise=noise)
    for h in handles:
        h.remove()

    # A parameter is reached iff the module that owns it was entered. Ownership is by
    # longest prefix: `a.b.weight` belongs to module `a.b`, not to `a`, and a parent
    # running does not mean the child did.
    #
    # Tied weights break the one-name-one-tensor assumption, and getting this wrong
    # invents dead weight that is not there. PaliGemma ties `lm_head.weight` to
    # `embed_tokens.weight`: the head module is never entered, but the same storage IS
    # the embedding table, which every forward reads, and safetensors stores it once
    # under whichever name it kept. So group by storage and call a storage reached if
    # ANY name for it has an entered owner.
    owners = {name for name, _ in module.named_modules()}
    by_storage: dict[int, dict] = {}
    for name, tensor in module.state_dict(keep_vars=True).items():
        owner = name.rsplit(".", 1)[0] if "." in name else ""
        e = by_storage.setdefault(tensor.data_ptr(), {
            "names": [], "bytes": tensor.numel() * tensor.element_size(), "reached": False})
        e["names"].append(name)
        e["reached"] |= owner in owners and owner in entered
    reached = [(" = ".join(e["names"]), e["bytes"]) for e in by_storage.values() if e["reached"]]
    unreached = [(" = ".join(e["names"]), e["bytes"]) for e in by_storage.values()
                 if not e["reached"]]

    total = sum(b for _, b in reached) + sum(b for _, b in unreached)
    dead = sum(b for _, b in unreached)
    # Report against the file as well as against memory. They differ -- the policy may
    # hold some parameters in a wider dtype than it stores them in -- and the number that
    # matters for an edge device's disk is the file.
    on_disk = (args.bundle / "model.safetensors").stat().st_size
    print(f"\nbundle       {args.bundle}")
    print(f"modules      {len(entered)} entered / {len(owners)} present")
    print(f"tensors      {len(reached)} reached / {len(unreached)} never entered")
    print(f"in memory    {total:,} B, {dead:,} unreached ({100 * dead / total:.2f}%)")
    print(f"on disk      {on_disk:,} B, {dead:,} unreached ({100 * dead / on_disk:.2f}%)")
    if unreached:
        print("\nshipped but never entered:")
        for name, nbytes in sorted(unreached, key=lambda x: -x[1]):
            print(f"  {nbytes:>14,}  {name}")
        print("\nEvery structural check passes on these. Only execution sees them.")
        if args.fail_on_unreached:
            raise SystemExit(1)
    else:
        print("\nevery shipped tensor is entered by the forward pass.")


if __name__ == "__main__":
    main(tyro.cli(Args))
