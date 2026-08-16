"""Assemble a deployable E7 bundle and refuse to ship an inconsistent one.

What the robot needs is produced by three unrelated steps and lands in three
unrelated places, in two different frameworks:

    checkpoints/<config>/<exp>/<step>/                    JAX, written by training
    checkpoints/<config>/<exp>/<step>_pytorch_lora_merged/  what actually deploys
    assets/<config>/<repo_id>/norm_stats.json             the de/normalisation
    <lerobot_home>/<repo_id>/meta/                        the prompt contract

Training writes JAX; the robot runs PyTorch. Copying the JAX ``params/`` is the
version of the classic deployment bug that at least fails loudly on the robot.
The quieter version is copying correct weights with a stale ``config.json``,
which leaves the robot to guess the slot count — and its guess is the three-slot
default, so the sequence length is wrong and nothing raises.

This script gathers the deployable pieces, recomputes the contract hash from the
config about to be deployed, and refuses rather than emitting a bundle whose
parts disagree. The result is exactly four files:

    model.safetensors  config.json  norm_stats.json  manifest.json

There is no ``params/`` and no ``tokenizer_config/`` in this format.

    uv run examples/e7/export_bundle.py \
        --config-name pi05_e7_v1_lora --exp-name e7_v1 --step 19999 \
        --out /path/to/e7_bundle_v1
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import struct
from pathlib import Path

import tyro
from e7_prompt import TokenizerSpec, build_manifest, verify_contract

from openpi.training import config as _config

HF_LEROBOT_HOME = Path.home() / ".cache" / "huggingface" / "lerobot"


@dataclasses.dataclass
class Args:
    config_name: str
    exp_name: str
    step: int
    out: Path
    """Bundle directory to create. Refuses to overwrite unless --force."""
    repo_id: str | None = None
    """Dataset the checkpoint was trained on. Defaults to the config's own."""
    dataset_meta: Path | None = None
    """Where prompt_contract.json lives. Defaults to the LeRobot dataset meta dir."""
    force: bool = False
    no_params: bool = False
    """Skip the weights (~5 GB) — for verifying the contract wiring alone."""
    assert_merge: str | None = None
    """Escape hatch for bundles converted before the merge state was stamped into the
    weights. Pass the state you have independently verified (e.g. `head_summed`) and the
    manifest will record that it was asserted rather than derived. Do not use it to
    declare something you have not measured — that is the failure this field exists to
    prevent."""


def inspect_weights(path: Path, asserted: str | None = None) -> dict:
    """Read the merge state off the weights themselves.

    The manifest used to assert this. It was wrong once and nothing caught it: a bundle
    that kept the output-projection adapter in the graph shipped with
    `bundle_format: pytorch_lora_merged` and no `attn_vec_merge` key, which made it
    byte-identical, as a manifest, to the defective bundle that folded with the ordinary
    rule. Two artefacts that behave differently cannot be told apart by the file that
    describes them. So derive it instead, and bind it to a hash of the bytes.
    """
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_len))
    declared = (header.get("__metadata__") or {}).get("attn_vec_merge")
    keys = [k for k in header if k != "__metadata__"]
    n_adapter = sum("o_lora" in k for k in keys)

    if n_adapter and declared == "head_summed":
        _fail(f"{path}: {n_adapter} o_lora tensors present but metadata says "
              f"'head_summed'. The weights and their own stamp disagree — reconvert.")
    if n_adapter:
        state, fmt = "runtime", "pytorch_lora_runtime"
    elif declared == "head_summed":
        state, fmt = "head_summed", "pytorch_lora_merged"
    elif asserted:
        state, fmt = asserted, "pytorch_lora_merged"
    else:
        _fail(
            f"{path}: cannot determine how the output-projection adapter was folded. "
            f"No o_lora tensors (so not a runtime bundle) and no attn_vec_merge stamp in "
            f"the safetensors metadata (so it predates the stamp, or was folded with the "
            f"ordinary rule). Both look identical from here and only one is correct. "
            f"Reconvert with examples/convert_jax_to_pytorch_lora_merged.py, or pass "
            f"--assert-merge <state> if you have verified it another way."
        )

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return {"attn_vec_merge": state, "bundle_format": fmt, "weights_sha256": h.hexdigest(),
            "attn_vec_merge_provenance": ("asserted by --assert-merge, not derived"
                                          if asserted and not n_adapter else "derived from weights"),
            "tensor_count": len(keys), "o_lora_tensors": n_adapter,
            "weights_bytes": path.stat().st_size}


def hash_params_tree(root: Path) -> tuple[str, int]:
    """Hash the JAX checkpoint this bundle was converted from.

    The manifest already names the checkpoint -- config, exp, step. A name is a claim.
    Two runs can reuse an exp_name, a step directory can be overwritten in place, and a
    checkpoint restored from a backup can differ from the one that trained. The
    defective bundle and the runtime bundle shipped byte-identical manifests both
    claiming `pytorch_lora_merged`; naming the checkpoint without binding it is the same
    failure one level upstream. The paper's "one checkpoint, two conversions" rests on
    this edge, so make it checkable rather than asserted.

    Orbax writes a directory, so hash the tree: each file's relative path and size, in
    sorted order, then its bytes. Paths and sizes are folded in because a file appearing,
    moving or being truncated changes the checkpoint even when no array byte does.
    """
    h = hashlib.sha256()
    total = 0
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        h.update(f"{f.relative_to(root).as_posix()}\0{f.stat().st_size}\0".encode())
        with f.open("rb") as fh:
            while chunk := fh.read(1 << 22):
                h.update(chunk)
        total += f.stat().st_size
    return h.hexdigest(), total


def _fail(msg: str) -> None:
    raise SystemExit(f"REFUSING TO EXPORT — {msg}")


def main(args: Args) -> None:
    train_cfg = _config.get_config(args.config_name)
    model = train_cfg.model
    repo_id = args.repo_id or train_cfg.data.repo_id
    if not repo_id:
        _fail(f"config {args.config_name!r} has no repo_id")
    if not (HF_LEROBOT_HOME / repo_id).is_dir():
        _fail(
            f"no dataset at {HF_LEROBOT_HOME / repo_id} for repo_id={repo_id!r}. "
            f"Either {args.config_name!r} still points at a placeholder, or the "
            "dataset was never converted on this machine"
        )

    ckpt = Path("checkpoints") / args.config_name / args.exp_name / str(args.step)
    if not (ckpt / "params").is_dir():
        _fail(f"no JAX checkpoint at {ckpt}")

    # The robot runs PyTorch. Training writes JAX, and a separate conversion step
    # produces what actually deploys: model.safetensors + config.json + assets/.
    # Shipping the JAX params/ directory instead is silently useless — it loads
    # nowhere on the robot — so refuse and name the command that fixes it.
    torch_dir = ckpt.parent / f"{args.step}_pytorch_lora_merged"
    if not args.no_params:
        if not (torch_dir / "model.safetensors").is_file():
            _fail(
                f"no PyTorch bundle at {torch_dir}. The robot cannot load JAX params.\n"
                f"    uv run examples/convert_jax_to_pytorch_lora_merged.py \\\n"
                f"        --checkpoint-dir {ckpt} --config-name {args.config_name}"
            )
        # A config.json written before the fields below were added leaves the robot
        # to guess slot count and LoRA range, and its guess is the 3-slot default.
        tcfg_path = torch_dir / "config.json"
        if not tcfg_path.is_file():
            _fail(f"{torch_dir} has model.safetensors but no config.json")
        tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
        missing = [k for k in ("config_name", "image_keys", "max_token_len", "pi05",
                               "vision_lora_layer_range") if k not in tcfg]
        if missing:
            _fail(
                f"{tcfg_path} predates the fields the robot needs: {missing}.\n"
                f"    Re-run the conversion; the current converter writes them."
            )
        if list(tcfg["image_keys"]) != list(model.image_keys):
            _fail(
                f"converted bundle has image_keys={tcfg['image_keys']} but the config "
                f"says {list(model.image_keys)} — the conversion is from a different run"
            )

    norm = Path(train_cfg.assets_base_dir or "assets") / args.config_name / repo_id / "norm_stats.json"
    if not norm.is_file():
        # assets_dir may be set on the data config instead.
        alt = Path("assets") / args.config_name / repo_id / "norm_stats.json"
        norm = alt if alt.is_file() else norm
    if not norm.is_file():
        _fail(f"no norm_stats at {norm} — run compute_norm_stats.py first")

    meta_dir = args.dataset_meta or (HF_LEROBOT_HOME / repo_id / "meta")
    contract_path = meta_dir / "prompt_contract.json"
    if not contract_path.is_file():
        _fail(
            f"no prompt_contract.json at {contract_path} — reconvert with a current "
            "converter so the contract is stamped alongside the dataset"
        )
    shipped = json.loads(contract_path.read_text(encoding="utf-8"))

    # The shipped contract was stamped at conversion time. Recompute it from the
    # config that is about to be deployed: if the model's tokenizer settings have
    # moved since, the tokens differ and this bundle would silently mis-serve.
    tok = TokenizerSpec(
        max_token_len=int(model.max_token_len),
        discrete_state_input=bool(model.discrete_state_input),
    )
    # `phase_style` became a required part of the payload in contract 1.2.0, when the
    # category family was added alongside the destination one, and this call was not
    # updated with it -- so exporting has been raising TypeError ever since and nobody
    # noticed, because no bundle had been cut since. It is read from the shipped
    # contract rather than defaulted: the two families produce different task strings
    # from the same episodes, and guessing here would ship a manifest describing a
    # prompt set the checkpoint never saw.
    shipped_phase_style = shipped.get("phase_style")
    if not shipped_phase_style:
        _fail("shipped contract has no phase_style — reconvert with a current converter")
    problems = verify_contract(
        shipped, shipped.get("prompt_style", ""), shipped.get("reference_layout") or {}, tok,
        phase_style=shipped_phase_style,
    )
    if problems:
        _fail("contract disagrees with the live config:\n    " + "\n    ".join(problems))

    # verify_contract only recomputes the hash from (style, tables, live tokenizer).
    # The tokenizer block PRINTED in the contract is a separate copy, and Jetson
    # reads that copy — so a stale or edited block would be believed even though
    # the hash still matches. Compare it explicitly.
    shipped_tok = shipped.get("tokenizer") or {}
    for key, live in (
        ("max_token_len", tok.max_token_len),
        ("discrete_state_input", tok.discrete_state_input),
    ):
        if key in shipped_tok and shipped_tok[key] != live:
            _fail(
                f"contract's tokenizer.{key}={shipped_tok[key]!r} but the live config "
                f"says {live!r} — the stored block is what Jetson reads, so this would "
                "be believed despite a matching hash. Reconvert."
            )

    if list(shipped.get("image_keys") or []) != list(model.image_keys):
        _fail(
            f"image_keys moved since conversion: contract={shipped.get('image_keys')} "
            f"config={list(model.image_keys)} — the sequence length changed, reconvert"
        )

    _E7_SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    out = args.out
    if out.exists():
        if not args.force:
            _fail(f"{out} exists (pass --force to replace)")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    manifest = build_manifest(
        shipped["prompt_style"],
        shipped.get("reference_layout") or {},
        tok,
        phase_style=shipped_phase_style,
        image_keys=tuple(model.image_keys),
        action_dim=int(model.action_dim),
        action_horizon=int(model.action_horizon),
    )
    # Read these off the weights rather than asserting them. `bundle_format` says which
    # shape loads on the robot; `attn_vec_merge` says which rule folded the action
    # expert's output-projection adapter -- the ordinary W + A@B is wrong for it, since
    # that operator's LoRA contracts the head axis twice, so folding per-head drops the
    # cross terms and keeps 27% of what the adapter contributes. Correct is to sum B over
    # heads first: dW = A @ (sum_n B). Bundles built either way have identical keys, so
    # strict loading cannot tell them apart, and neither can a manifest that merely
    # claims one. inspect_weights refuses to export anything it cannot identify.
    # --no-params ships no weights, so there is nothing to read the merge state off.
    # Say "unknown" rather than inherit the last known good answer.
    weights = ({"bundle_format": "metadata-only", "attn_vec_merge": "unknown",
                "weights_sha256": None, "weights_bytes": None, "tensor_count": None,
                "attn_vec_merge_provenance": "no weights in this bundle"}
               if args.no_params else
               inspect_weights(torch_dir / "model.safetensors", args.assert_merge))
    # The upstream end of the lineage: bind the checkpoint by content, not by name.
    src_sha, src_bytes = hash_params_tree(ckpt / "params")
    manifest |= {
        "source_checkpoint": ckpt.as_posix(),
        "source_params_sha256": src_sha,
        "source_params_bytes": src_bytes,
        "bundle_format": weights["bundle_format"],
        "attn_vec_merge": weights["attn_vec_merge"],
        # Binds every claim above to the bytes they describe. Compare this, not the name
        # of the directory -- `_fixed` was the runtime bundle and `_merged` the corrected
        # one, which the names do not say.
        "weights_sha256": weights["weights_sha256"],
        "weights_bytes": weights["weights_bytes"],
        "tensor_count": weights["tensor_count"],
        "attn_vec_merge_provenance": weights["attn_vec_merge_provenance"],
        "bundle_entries": ["model.safetensors", "config.json", "norm_stats.json", "manifest.json"],
        "config_name": args.config_name,
        "exp_name": args.exp_name,
        "step": args.step,
        "repo_id": repo_id,
        # Everything the executor has to get right, stated rather than implied.
        "state": {
            "dim": 7,
            "layout": "[j1..j6 degrees absolute, gripper]",
            "prenormalised": False,
            "note": "pass raw values; the policy applies norm_stats internally",
        },
        "action": {
            "shape": [int(model.action_horizon), 7],
            "semantics": "sequential joint delta, deg/frame",
            "gripper_index": 6,
            "gripper_semantics": "absolute, not a delta",
            "denormalised_on_output": True,
            "integration": (
                "anchor q=q_measured at the start of a chunk, accumulate deltas open-loop, "
                "re-anchor when the next chunk is taken"
            ),
            # How many of the 16 get executed before re-inferring is NOT settled for
            # this arm. The E6 runtime consumed the first 8 and re-inferred, which
            # makes the policy refresh 2 Hz while commands still leave at 16 Hz.
            # Recorded as unset so nobody reads a default as a decision.
            "steps_executed_per_chunk": None,
            "steps_executed_precedent": {
                "value": 8, "source": "E6 ROS2 receding-horizon runtime",
                "note": "not verified on xArm6",
            },
        },
        "control": {"fps": 16, "dt_ms": 62.5, "chunk_seconds": int(model.action_horizon) / 16},
    }
    # The loader reads checkpoint_dir/"assets"/asset_id/norm_stats.json --
    # policy_config.py:62 -> checkpoints.py:111 -> normalize.py:143 -- so the file goes
    # under the asset id, not at the bundle root and not under the config name. A copy
    # at the root was what this wrote before, and `create_trained_policy` would have
    # raised FileNotFoundError on the robot rather than degrading quietly.
    ns_dir = out / "assets" / repo_id
    ns_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(norm, ns_dir / "norm_stats.json")
    manifest["norm_stats_path_in_bundle"] = f"assets/{repo_id}/norm_stats.json"
    manifest["bundle_entries"] = ["model.safetensors", "config.json",
                                  f"assets/{repo_id}/norm_stats.json", "manifest.json"]
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for extra in ("e7_context.json", "tasks.jsonl"):
        if (meta_dir / extra).is_file():
            shutil.copy2(meta_dir / extra, out / extra)

    if args.no_params:
        print("  (--no-params: weights not copied)")
    else:
        print(f"  copying PyTorch bundle from {torch_dir} …")
        shutil.copy2(torch_dir / "model.safetensors", out / "model.safetensors")
        shutil.copy2(torch_dir / "config.json", out / "config.json")
        # The manifest's hash was taken from the source. Re-take it from what shipped, so
        # the claim describes the bytes in this directory and not the ones it was copied
        # from. A truncated or half-written copy is exactly the case a stale hash hides.
        shipped_hash = inspect_weights(out / "model.safetensors",
                                       args.assert_merge)["weights_sha256"]
        if shipped_hash != weights["weights_sha256"]:
            _fail(f"copy does not match source: {shipped_hash[:16]} != "
                  f"{weights['weights_sha256'][:16]}")
        print(f"  weights_sha256 {shipped_hash[:16]}…  ({weights['tensor_count']} tensors, "
              f"attn_vec_merge={weights['attn_vec_merge']})")

    # Everything the two machines have to agree on, asserted here rather than left to
    # a reader. The slot assignment is the one that fails silently: base/left_wrist/
    # right_wrist are positional names, the third is the label camera, and a tree that
    # orders them differently serves a working model perfectly wrong inputs.
    print("\n  contract:")
    for label, got, want in (
        ("image slots", tuple(model.image_keys), _E7_SLOTS),
        ("label slot is 3rd", model.image_keys[2] if len(model.image_keys) > 2 else None,
         "right_wrist_0_rgb"),
        ("discrete_state_input", bool(model.discrete_state_input), True),
        ("max_token_len", int(model.max_token_len), 200),
        ("action_dim", int(model.action_dim), 32),
        ("action_horizon", int(model.action_horizon), 16),
        ("sequence length", 256 * len(model.image_keys) + int(model.max_token_len)
         + int(model.action_horizon), 984),
        ("phase style", shipped_phase_style, "category"),
        ("norm_stats keys", tuple(sorted(json.loads(
            (ns_dir / "norm_stats.json").read_text())["norm_stats"])), ("actions", "state")),
    ):
        ok = got == want
        print(f"    {'OK  ' if ok else 'FAIL'} {label:<22} {got}")
        if not ok:
            _fail(f"{label}: bundle says {got!r}, contract says {want!r}")

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
    print(f"\nBundle written: {out}  ({size:.2f} GB)")
    print(f"  source_params_sha256 {src_sha[:16]}\u2026  ({src_bytes / 2**30:.2f} GiB "
          f"at {ckpt}/params)")
    print(f"  prompt_contract_hash {manifest['prompt_contract_hash']}")
    print(f"  style {manifest['prompt_style']}  seq {manifest['total_sequence_length']}"
          f"  chunk {manifest['control']['chunk_seconds']:.3f}s")
    print("\nBundle contents: model.safetensors · config.json · norm_stats.json · manifest.json")
    print("  (no params/ and no tokenizer_config/ — those are not part of this format)")
    print("\nJetson side:")
    print("  1. install the SAME e7_prompt version (pip install examples/e7/e7_prompt)")
    print("  2. compare the rendered prompt strings against meta/tasks.jsonl, and the")
    print("     plaintext manifest values (rig_layout, tokenizer.discrete_state_input).")
    print("     Do NOT compare prompt_contract_hash across machines: the payloads are")
    print("     assembled independently and never agree. That hash is for this repo's")
    print("     own export-time check, where both sides come from the same package.")
    print("  3. target_shelf is NOT pinned here. Signs get shuffled, so read the live")
    print("     layout and reverse-index it; reference_layout is a default, not truth")


if __name__ == "__main__":
    main(tyro.cli(Args))
