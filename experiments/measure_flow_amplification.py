"""Boundary (1): how far a fold error travels through the flow integrator.

The claim this measures is that an integrated action head tolerates less deployment
numerical error than a single-forward policy: the defective fold's per-step velocity
error compounds over the Euler steps instead of averaging out, while the derived fold
converges. The log carried those numbers with no record of how many observations, how
many noise draws, or which reference produced them -- which is exactly the failure the
five-boundary contract is about, one level up in our own evidence. So this script records
its conditions with the result and writes both to JSON.

The reference is the runtime bundle: it is the only arm that evaluates the adapter the
way JAX does, so it is what any fold is supposed to reproduce. Noise is pinned per draw
and shared across arms -- `Policy.infer` splits its rng on every call, so an unpinned
comparison measures sampling, not folding.

    uv run experiments/measure_flow_amplification.py --out $PLF_WORK/flow_amp.json
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import dataclasses
import gc
import glob
import hashlib
import io
import json
import pathlib
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import tyro
from PIL import Image

import openpi.policies.policy_config as _policy_config
import openpi.training.config as _config


@dataclasses.dataclass
class Args:
    out: pathlib.Path
    config_name: str = "pi05_xarm6_grounded_lora"
    repo_id: str = "local/xarm6_books_v4"
    reference: pathlib.Path = (WORK / "xarm6_bundle_v1_fixed")
    """The runtime arm -- adapter still in the graph. This is the parity reference."""
    defective: pathlib.Path = (WORK / "xarm6_bundle_v1")
    corrected: pathlib.Path = (WORK / "xarm6_bundle_v1_merged")
    dropped: pathlib.Path | None = None
    """Defect type (a): the upstream converter's output, adapter never read. Optional."""
    episodes: int = 8
    """Parquet files sampled from the dataset."""
    frames_per_episode: int = 3
    draws: int = 5
    """Pinned noise draws per observation, shared across every arm and step count."""
    seed: int = 20260816
    steps: tuple[int, ...] = (1, 2, 5, 10)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _observations(repo_id: str, episodes: int, per_episode: int, seed: int) -> list[dict]:
    root = pathlib.Path.home() / ".cache/huggingface/lerobot" / repo_id
    tasks = [json.loads(line)["task"] for line in open(root / "meta/tasks.jsonl")]
    dec = lambda cell: np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))  # noqa: E731
    files = sorted(glob.glob(str(root / "data/*/*.parquet")))
    rng = np.random.RandomState(seed)
    obs = []
    for f in [files[i] for i in rng.permutation(len(files))[:episodes]]:
        d = pd.read_parquet(f)
        # Spread the samples over the episode rather than clustering at one phase: the
        # fold error enters through the attention output projection, and how much the
        # policy leans on that depends on where in the task it is.
        # Which cameras a dataset carries is the embodiment's business, not this
        # script's: E7 ships three and E6 two. Take whichever image columns are there
        # so the same measurement runs on both control arms.
        cams = [c for c in ("exterior_image_1_left", "exterior_image_2_left", "label_image")
                if c in d.columns]
        for t in [(k + 1) * len(d) // (per_episode + 1) for k in range(per_episode)]:
            r = d.iloc[t]
            obs.append({**{f"observation/{c}": dec(r[c]) for c in cams},
                        "observation/state": np.asarray(r["state"], np.float32),
                        "prompt": tasks[int(r["task_index"])]})
    return obs


def main(args: Args) -> None:
    base = _config.get_config(args.config_name)
    obs = _observations(args.repo_id, args.episodes, args.frames_per_episode, args.seed)
    noise = [np.random.RandomState(args.seed + i).standard_normal(
        (base.model.action_horizon, base.model.action_dim)).astype(np.float32)
        for i in range(args.draws)]
    arms = [("runtime", args.reference, True), ("ordinary", args.defective, False),
            ("derived", args.corrected, False)]
    if args.dropped is not None:
        arms.append(("dropped", args.dropped, False))
    print(f"{len(obs)} observations x {len(noise)} pinned draws x {len(args.steps)} step counts "
          f"x {len(arms)} arms = {len(obs) * len(noise) * len(args.steps) * len(arms)} inferences",
          flush=True)

    got: dict[tuple[str, int], np.ndarray] = {}
    for arm, path, runtime in arms:
        for steps in args.steps:
            cfg = dataclasses.replace(base, model=dataclasses.replace(
                base.model, attn_vec_lora_runtime=runtime, pytorch_compile_mode=None))
            policy = _policy_config.create_trained_policy(
                cfg, path, sample_kwargs={"num_steps": steps})
            t0 = time.monotonic()
            got[arm, steps] = np.stack(
                [[np.asarray(policy.infer(dict(o), noise=z)["actions"])[:16, :7] for z in noise]
                 for o in obs])
            print(f"  {arm:9s} {steps:2d}-step  {got[arm, steps].shape}  "
                  f"{time.monotonic() - t0:.0f}s", flush=True)
            del policy
            gc.collect()
            torch.cuda.empty_cache()

    rows = []
    for arm, _, _ in arms[1:]:
        for steps in args.steps:
            a, ref = got[arm, steps], got["runtime", steps]
            d = a - ref
            # Per-observation rel, so the spread is reportable rather than one pooled number.
            per_obs = [float(np.linalg.norm(d[i]) / max(np.linalg.norm(ref[i]), 1e-12))
                       for i in range(len(obs))]
            rows.append({"arm": arm, "num_steps": steps,
                         "rel": float(np.linalg.norm(d) / max(np.linalg.norm(ref), 1e-12)),
                         "rel_per_obs_median": float(np.median(per_obs)),
                         "rel_per_obs_p05": float(np.percentile(per_obs, 5)),
                         "rel_per_obs_p95": float(np.percentile(per_obs, 95)),
                         "cos": float((a * ref).sum() / max(
                             np.linalg.norm(a) * np.linalg.norm(ref), 1e-12)),
                         "max_abs_deg": float(np.abs(d).max())})

    conditions = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "boundary": "1 -- numerical parity across the JAX to PyTorch conversion",
        "hardware_tag": "[R] RTX A5000 (conversion and numerical validation only; "
                        "never mixed with Jetson numbers)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "script": "experiments/measure_flow_amplification.py",
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                 text=True).stdout.strip(),
        "config_name": args.config_name, "repo_id": args.repo_id,
        "n_observations": len(obs), "episodes": args.episodes,
        "frames_per_episode": args.frames_per_episode,
        "n_noise_draws": args.draws, "seed": args.seed,
        "sample_unit": "one (16, 7) action chunk per (observation, noise draw)",
        "noise": "pinned per draw and shared across arms and step counts",
        "reference": {"arm": "runtime", "path": str(args.reference),
                      "weights_sha256": _sha256(args.reference / "model.safetensors"),
                      "why": "the only arm that evaluates the adapter as JAX does"},
        "arms": {arm: {"path": str(p), "weights_sha256": _sha256(p / "model.safetensors")}
                 for arm, p, _ in arms},
        "reference_did_not_move": "training commit eb60745 to HEAD touches sample_actions "
                                  "in no way; see log 11.0",
    }
    args.out.write_text(json.dumps({"conditions": conditions, "rows": rows}, indent=2),
                        encoding="utf-8")

    print(f"\n{'arm':<10}{'steps':>6}{'rel':>10}{'p05':>9}{'p95':>9}{'cos':>10}{'max|d| deg':>13}")
    for r in rows:
        print(f"{r['arm']:<10}{r['num_steps']:>6}{r['rel']:>10.4f}"
              f"{r['rel_per_obs_p05']:>9.4f}{r['rel_per_obs_p95']:>9.4f}"
              f"{r['cos']:>10.5f}{r['max_abs_deg']:>13.4f}")
    print(f"\nconditions + rows -> {args.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
