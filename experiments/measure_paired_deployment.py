"""Boundary (1), policy level: what the fold does to the action field, bundle as the only variable.

Log section 4.5 carried this comparison -- trajectory reconstruction, sample noise, sign
agreement, bias, and a phase breakdown -- from an earlier session whose script was not
kept. The numbers could not be regenerated, which is the same failure the five-boundary
contract is about, one level up in our own evidence. This script replaces them and writes
its conditions next to its results.

Everything except the bundle is held fixed: one config, one dataset, one set of
observations, and noise pinned per draw and shared across arms. `Policy.infer` splits its
rng on every call, so an unpinned comparison measures sampling, not folding.

Observations are stratified by how much motion the demonstration actually asks for over
the chunk, because a fold error in the attention output projection shows up in proportion
to how hard the policy is leaning on that projection.

Phases are derived here from the gripper channel rather than read from the corpus: the
parquet does not carry the converter's phase labels, and section 5.3 measured the labels
to be a fixed offset from the gripper signal (close - label[grasp] = +15 frames, zero
deviation across all 117 episodes). The derivation rule is recorded in the output so the
phase rows are read as this script's segmentation, not as the corpus labels.

    uv run experiments/measure_paired_deployment.py --out $PLF_WORK/paired_deploy.json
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

HORIZON = 16
DOF = 7
PHASES = ("approach", "lift", "carry", "insert", "release")


@dataclasses.dataclass
class Args:
    out: pathlib.Path
    config_name: str = "pi05_xarm6_grounded_lora"
    repo_id: str = "local/xarm6_books_v4"
    reference: pathlib.Path = (WORK / "xarm6_bundle_v1_fixed")
    """The runtime arm -- adapter still in the graph. Parity reference."""
    defective: pathlib.Path = (WORK / "xarm6_bundle_v1")
    corrected: pathlib.Path = (WORK / "xarm6_bundle_v1_merged")
    strata: int = 5
    per_stratum: int = 10
    draws: int = 10
    seed: int = 20260817
    bootstrap: int = 10_000


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _phase_of(idx: int, close: int | None, open_: int | None, n: int) -> str:
    """Segment an episode from the gripper channel alone -- see the module docstring."""
    if close is None or open_ is None or not (0 < close < open_ < n):
        return "carry"
    if idx < close:
        return "approach"
    span = open_ - close
    if idx < close + max(1, span // 5):
        return "lift"
    if idx >= open_:
        return "release"
    if idx >= open_ - max(1, span // 5):
        return "insert"
    return "carry"


def _candidates(repo_id: str) -> tuple[list[dict], list[str]]:
    root = pathlib.Path.home() / ".cache/huggingface/lerobot" / repo_id
    tasks = [json.loads(line)["task"] for line in open(root / "meta/tasks.jsonl")]
    files = sorted(glob.glob(str(root / "data/*/*.parquet")))
    cams = None
    out = []
    for f in files:
        d = pd.read_parquet(f)
        if cams is None:
            cams = [c for c in ("exterior_image_1_left", "exterior_image_2_left", "label_image")
                    if c in d.columns]
        act = np.stack(d["action"].values).astype(np.float32)
        grip = act[:, 6]
        # The gripper channel is commanded state, so a level crossing is the event.
        lo, hi = float(grip.min()), float(grip.max())
        thresh = (lo + hi) / 2.0
        closed = grip > thresh if grip[0] < thresh else grip < thresh
        idx = np.flatnonzero(closed)
        close = int(idx[0]) if idx.size else None
        open_ = int(idx[-1]) + 1 if idx.size else None
        n = len(d)
        for t in range(n - HORIZON):
            fut = act[t:t + HORIZON, :DOF]
            out.append({"file": f, "row": t, "cams": cams,
                        "demand": float(np.abs(fut[:, :6]).sum()),
                        "phase": _phase_of(t, close, open_, n),
                        "future": fut})
    return out, tasks


def _load(c: dict, tasks: list[str]) -> dict:
    d = pd.read_parquet(c["file"])
    r = d.iloc[c["row"]]
    dec = lambda cell: np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))  # noqa: E731
    return {**{f"observation/{k}": dec(r[k]) for k in c["cams"]},
            "observation/state": np.asarray(r["state"], np.float32),
            "prompt": tasks[int(r["task_index"])]}


def _metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """pred (n, draws, 16, 7); true (n, 16, 7). Per-observation values, joints only."""
    p, t = pred[..., :6], true[:, None, :, :6]
    mean = p.mean(axis=1)
    return {
        # Spread across draws at fixed observation and fixed noise set -- the policy's own
        # sampling width, in degrees, not an error against the demonstration.
        "sample_noise_deg": np.sqrt(((p - p.mean(axis=1, keepdims=True)) ** 2).mean(axis=(1, 2, 3))),
        "cosine": np.array([float((mean[i] * true[i, :, :6]).sum() /
                                  max(np.linalg.norm(mean[i]) * np.linalg.norm(true[i, :, :6]), 1e-12))
                            for i in range(len(true))]),
        # Both against the demonstrated per-step delta, elementwise over (16 steps, 6 joints).
        "sign_agreement": (np.sign(mean) == np.sign(t[:, 0])).mean(axis=(1, 2)),
        "bias_deg": np.abs(mean - t[:, 0]).mean(axis=(1, 2)),
    }


def _cumcos(pred: np.ndarray, true: np.ndarray, s: int) -> np.ndarray:
    """Cosine between the s-step cumulative displacement and the demonstrated one."""
    p = pred[..., :s, :6].sum(axis=2).mean(axis=1)
    t = true[:, :s, :6].sum(axis=1)
    return np.array([float((p[i] * t[i]).sum() /
                           max(np.linalg.norm(p[i]) * np.linalg.norm(t[i]), 1e-12))
                     for i in range(len(t))])


def _boot(a: np.ndarray, b: np.ndarray, seed: int, B: int) -> tuple[float, float]:
    """Paired bootstrap over observations on the difference b - a."""
    rng = np.random.RandomState(seed)
    n = len(a)
    d = b - a
    draws = d[rng.randint(0, n, size=(B, n))].mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main(args: Args) -> None:
    base = _config.get_config(args.config_name)
    cands, tasks = _candidates(args.repo_id)
    rng = np.random.RandomState(args.seed)

    # Stratify by demanded motion so the comparison spans the range the corpus actually
    # contains instead of concentrating wherever frames are densest.
    demand = np.array([c["demand"] for c in cands])
    edges = np.quantile(demand, np.linspace(0, 1, args.strata + 1))
    picked = []
    for k in range(args.strata):
        lo, hi = edges[k], edges[k + 1]
        pool = np.flatnonzero((demand >= lo) & (demand <= hi if k == args.strata - 1 else demand < hi))
        picked += [cands[i] for i in rng.choice(pool, size=args.per_stratum, replace=False)]
    obs = [_load(c, tasks) for c in picked]
    true = np.stack([c["future"] for c in picked])
    phases = [c["phase"] for c in picked]

    noise = [np.random.RandomState(args.seed + i).standard_normal(
        (base.model.action_horizon, base.model.action_dim)).astype(np.float32)
        for i in range(args.draws)]
    arms = [("runtime", args.reference, True), ("ordinary", args.defective, False),
            ("derived", args.corrected, False)]
    print(f"{len(obs)} inputs x {len(noise)} pinned draws x {len(arms)} arms = "
          f"{len(obs) * len(noise) * len(arms)} inferences", flush=True)

    cache = args.out.with_suffix(".preds.npz")
    got: dict[str, np.ndarray] = {}
    if cache.exists():
        z = np.load(cache)
        if all(a in z for a, _, _ in arms) and z["runtime"].shape[0] == len(obs):
            got = {a: z[a] for a, _, _ in arms}
            print(f"reusing cached predictions {cache}", flush=True)
    for arm, path, runtime in [a for a in arms if a[0] not in got]:
        cfg = dataclasses.replace(base, model=dataclasses.replace(
            base.model, attn_vec_lora_runtime=runtime, pytorch_compile_mode=None))
        policy = _policy_config.create_trained_policy(cfg, path)
        t0 = time.monotonic()
        got[arm] = np.stack([[np.asarray(policy.infer(dict(o), noise=z)["actions"])[:HORIZON, :DOF]
                              for z in noise] for o in obs])
        print(f"  {arm:9s} {got[arm].shape}  {time.monotonic() - t0:.0f}s", flush=True)
        del policy
        gc.collect()
        torch.cuda.empty_cache()

    np.savez_compressed(cache, true=true, **got)
    per_arm = {arm: _metrics(got[arm], true) for arm, _, _ in arms}
    recon = {arm: {s: _cumcos(got[arm], true, s) for s in (1, 8, HORIZON)} for arm, _, _ in arms}

    result = {
        "reconstruction": [
            {"steps": s, **{arm: float(np.median(recon[arm][s])) for arm, _, _ in arms}}
            for s in (1, 8, HORIZON)],
        "distribution": [
            {"metric": m,
             **{arm: float(np.mean(per_arm[arm][m])) for arm, _, _ in arms},
             "ci95_derived_minus_ordinary": _boot(
                 per_arm["ordinary"][m], per_arm["derived"][m], args.seed, args.bootstrap)}
            for m in ("sample_noise_deg", "cosine", "sign_agreement", "bias_deg")],
        "by_phase": [
            {"phase": ph, "n": int(sum(p == ph for p in phases)),
             **{arm: float(np.median(recon[arm][HORIZON][[i for i, p in enumerate(phases)
                                                          if p == ph]]))
                for arm, _, _ in arms}}
            for ph in PHASES if any(p == ph for p in phases)],
    }

    conditions = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "boundary": "1 -- numerical parity, evaluated at the policy output",
        "hardware_tag": "[R] RTX A5000 (conversion and numerical validation only; "
                        "never mixed with Jetson numbers)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "script": "experiments/measure_paired_deployment.py",
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                 text=True).stdout.strip(),
        "config_name": args.config_name, "repo_id": args.repo_id,
        "n_inputs": len(obs), "strata": args.strata, "per_stratum": args.per_stratum,
        "stratified_by": "sum |demonstrated joint delta| over the 16-step chunk",
        "stratum_edges": [float(e) for e in edges],
        "n_noise_draws": args.draws, "seed": args.seed, "bootstrap_B": args.bootstrap,
        "sample_unit": "one (16, 7) action chunk per (input, noise draw)",
        "noise": "pinned per draw and shared across arms",
        "only_variable": "the bundle -- config, dataset, inputs, noise and code are identical",
        "phase_source": "derived in this script from the gripper channel of `action`: "
                        "close = first crossing, open = last, approach < close, "
                        "lift = first fifth of the closed span, insert = last fifth, "
                        "release >= open, carry otherwise. NOT the converter's labels.",
        "joints_only": "all metrics use dims 0..5; the gripper channel is excluded",
        "reference": {"arm": "runtime", "path": str(args.reference),
                      "weights_sha256": _sha256(args.reference / "model.safetensors")},
        "arms": {arm: {"path": str(p), "weights_sha256": _sha256(p / "model.safetensors")}
                 for arm, p, _ in arms},
    }
    args.out.write_text(json.dumps({"conditions": conditions, "result": result}, indent=2),
                        encoding="utf-8")

    print(f"\n{'steps':>6}{'runtime':>10}{'ordinary':>10}{'derived':>10}   (median cum cos)")
    for r in result["reconstruction"]:
        print(f"{r['steps']:>6}{r['runtime']:>10.3f}{r['ordinary']:>10.3f}{r['derived']:>10.3f}")
    print(f"\n{'metric':<18}{'runtime':>10}{'ordinary':>10}{'derived':>10}   95% CI (derived-ordinary)")
    for r in result["distribution"]:
        lo, hi = r["ci95_derived_minus_ordinary"]
        print(f"{r['metric']:<18}{r['runtime']:>10.3f}{r['ordinary']:>10.3f}"
              f"{r['derived']:>10.3f}   [{lo:+.3f}, {hi:+.3f}]")
    print(f"\n{'phase':<10}{'n':>4}{'runtime':>10}{'ordinary':>10}{'derived':>10}")
    for r in result["by_phase"]:
        print(f"{r['phase']:<10}{r['n']:>4}{r['runtime']:>10.3f}"
              f"{r['ordinary']:>10.3f}{r['derived']:>10.3f}")
    print(f"\nconditions + result -> {args.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
