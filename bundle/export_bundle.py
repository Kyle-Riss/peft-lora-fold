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

    uv run bundle/export_bundle.py \
        --config-name pi05_xarm6_v1_lora --exp-name xarm6_v1 --step 19999 \
        --out /path/to/xarm6_bundle_v1
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import shutil
import struct
from pathlib import Path

import tyro
from scene_text_prompt import TokenizerSpec, build_manifest, verify_contract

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
    cag_omega: float | None = None
    """Emit the guidance contract alongside the weights, at this omega.

    Category-augmented guidance is not a weight -- it is how the policy is run: a
    conditional and a category-neutral branch integrated together at every denoising
    step. Omega and the neutral wording are therefore part of the policy's behaviour,
    not notes about an experiment, and a bundle that ships the weights without them
    describes a different policy than the one that was validated. Left unset, the
    bundle carries no guidance contract and the robot runs a single branch."""
    assert_rendered_prompts: bool = False
    """Export even though the contract hash moved, having verified the deployed prompts
    another way: every task string in the dataset re-renders byte-identically from the
    live templates.

    The hash covers ALL phase-template families on purpose -- editing a family a run does
    not use still has to invalidate the checkpoint, because the families are the
    manipulated variable of the main ablation. So adding a family legitimately moves the
    hash without touching a single deployed prompt, and there is no way for the hash alone
    to tell that case from a real drift.

    This flag does not skip the check. It re-renders the dataset's task strings from the
    live templates and refuses unless every one matches, then records in the manifest that
    the hash diverged and what was verified instead. Use it only for that case."""
    assert_merge: str | None = None
    """Escape hatch for bundles converted before the merge state was stamped into the
    weights. Pass the state you have independently verified (e.g. `head_summed`) and the
    manifest will record that it was asserted rather than derived. Do not use it to
    declare something you have not measured — that is the failure this field exists to
    prevent."""


# Families that name the destination in the prompt. The policy is supposed to read the
# shelf signs and work out where to go; a prompt that says "to the left shelf" hands it
# the answer. The arm then performs better and the experiment measures nothing, and
# nothing in the logs distinguishes the two. So such a family must never leave in a
# bundle, however it got selected.
_DESTINATION_NAMING_STYLES = ("destination", "both")


def _tensor_contract(weights: Path, *, qg_required: bool = True) -> dict:
    """Read the M2' tensors out of the weights and record what is actually there.

    The manifest names a checkpoint and a config; both are claims. This is not -- it is
    the list of tensors the deployed policy needs, with the shape and dtype found in the
    file being shipped. A bundle that lost the grounding adapter fails this here rather
    than on the robot, where its absence does not look like an absence: the policy still
    runs, and the guidance it ships with then pushes it the wrong way.
    """
    from openpi.models_pytorch import pi0_pytorch as _pt  # noqa: F401  (import guard only)

    with weights.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_len))

    # `qg_required` comes from the config being exported, not from a flag. The MCP-era
    # configs set `query_grounding=False`: the adapter is never built, so the checkpoint
    # cannot contain it and no guidance ships with the bundle (`--cag-omega` unset, so
    # there is no `cag_config.json`). The failure this check exists to catch -- a bundle
    # that lost the adapter while still shipping guidance that assumes it -- cannot
    # occur there. `camera_role` stays required in both cases.
    required = {
        "camera_role": "camera_role",
    } | ({} if not qg_required else {
        "qg.w_q.weight": "query_grounding/w_q/kernel",
        "qg.w_q.bias": "query_grounding/w_q/bias",
        "qg.w_z.weight": "query_grounding/w_z/kernel",
        "qg.w_z.bias": "query_grounding/w_z/bias",
        "qg.a.weight": "query_grounding/a/kernel",
        "qg.a.bias": "query_grounding/a/bias",
        "qg_gamma": "query_grounding/gamma",
        "qg.ln.weight": "query_grounding/ln/scale",
        "qg.ln.bias": "query_grounding/ln/bias",
    })
    absent = [k for k in required if k not in header]
    if absent:
        _fail(
            f"{weights} is missing {len(absent)} of the tensors the grounding adapter is "
            f"made of: {absent}. Either the checkpoint predates M2' or the converter "
            f"dropped them. Shipping it would deploy the baseline under this bundle's name."
        )
    return {
        "required_inference_modules": (["camera_role", "query_grounding"] if qg_required
                                       else ["camera_role"]),
        "query_grounding": ("required" if qg_required
                            else "not applicable -- config sets query_grounding=False"),
        # `_grounding_loss` is the only reader of these and it runs solely during training.
        "training_only_not_shipped": ["query_grounding/p_q", "query_grounding/p_v"],
        "tensors": [
            {
                "dest_key": dst,
                "source_path": src,
                "conversion_rule": "transpose" if dst.endswith(".weight") and "ln" not in dst
                                    and dst != "camera_role" else "asis",
                "required": True,
                "shape": header[dst]["shape"],
                # safetensors writes "BF16"; spell it the way torch does so the two
                # sides of a comparison are not tripped up by the abbreviation.
                "dtype": {"bf16": "bfloat16", "f32": "float32", "f16": "float16"}.get(
                    header[dst]["dtype"].lower(), header[dst]["dtype"].lower()
                ),
            }
            for dst, src in required.items()
        ],
    }


def _build_cag_config(phase_style: str, tok: TokenizerSpec, omega: float, meta_dir: Path) -> dict:
    """Derive the guidance contract, and refuse if a neutral prompt changes the length.

    The neutral branch replaces the category word with a filler. The replacement has to
    tokenize to the same length: the action suffix's positions are laid out after the
    prompt, so a branch that is one token shorter evaluates its velocity field at
    different positions than the branch it is being mixed with. That mistake once
    inverted the CAG result, and it leaves no trace in any log -- so the lengths are
    measured here rather than asserted.
    """
    from scene_text_prompt import templates as _tmpl

    from openpi.models import tokenizer as _tok

    words = sorted({_tmpl.CATEGORY_TEXT.get(c, c) for c in _tmpl.CANONICAL_CATEGORIES})
    tokenizer = _tok.PaligemmaTokenizer(max_len=tok.max_token_len)
    rule, checks = {}, []
    for word in words:
        # One filler token per category token, so the substitution is length-preserving by
        # construction -- and measured below, because "by construction" is what the
        # liberal_arts case already broke once.
        filler = "target" if len(word.split()) == 1 else "target item"
        rule[word] = filler
        lens = []
        for text in (f"carry the {word} book to the appropriate shelf",
                     f"carry the {filler} book to the appropriate shelf"):
            _tokens, mask = tokenizer.tokenize(text)
            lens.append(int(mask.sum()))
        checks.append({"category": word, "filler": filler, "conditioned_tokens": lens[0],
                       "neutral_tokens": lens[1], "equal": lens[0] == lens[1]})
    bad = [c for c in checks if not c["equal"]]
    if bad:
        _fail(
            "the neutral prompt rule does not preserve token length: "
            + "; ".join(f"{c['category']}->{c['filler']} {c['conditioned_tokens']}!={c['neutral_tokens']}"
                        for c in bad)
            + ". The two guidance branches would be evaluated at different positions."
        )
    return {
        "contract_version": "v1",
        "enabled": True,
        "guidance_scale": float(omega),
        "form": "cfg_velocity_mix",
        "mix_at": "every_denoising_step",
        "denoise_steps": 10,
        "phase_style": phase_style,
        "conditioned_prompt": "the category-specific string from tasks.jsonl, verbatim",
        "neutral_prompt_rule": rule,
        "neutral_token_lengths": checks,
        "neutral_must_match_token_length": True,
        "branch_metadata": ("each branch carries its own KV cache, attention mask, prefix "
                            "length and position indices; sharing any of them is forbidden"),
        "note": ("Mixing once on the final action is not equivalent: the destination statistic "
                 "is computed on 3-way centered actions, where a linear mix cancels and omega "
                 "has no effect. Changing omega or the neutral wording makes this a different "
                 "policy from the one that was validated."),
    }


def _verify_rendered_prompts(meta_dir: Path, phase_style: str, problems: list[str]) -> dict:
    """Re-render the dataset's task strings and require every one to match."""
    if phase_style in _DESTINATION_NAMING_STYLES:
        _fail(
            f"phase_style={phase_style!r} puts the destination in the prompt. That is the "
            f"answer the policy is meant to read off the shelf signs, so a bundle carrying "
            f"it cannot be used for the grounding claim. Export the category family."
        )
    from scene_text_prompt import templates as _tmpl

    tasks_path = meta_dir / "tasks.jsonl"
    if not tasks_path.is_file():
        _fail(f"--assert-rendered-prompts needs {tasks_path} to check against")
    shipped_tasks = [json.loads(line)["task"] for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # CATEGORY_TEXT is an override table, not the mapping: it holds only the one
    # canonical name whose prompt form differs (`liberal_arts` -> "liberal arts").
    # The categories themselves are the canonical values, so derive the prompt words
    # from those and let CATEGORY_TEXT rewrite the ones it covers.
    words = sorted({_tmpl.CATEGORY_TEXT.get(c, c) for c in _tmpl.CANONICAL_CATEGORIES})
    family = _tmpl.PHASE_TEMPLATE_SETS[phase_style]
    renderable = set()
    for group in family.values():
        for template in group:
            for category in words:
                for destination in ("left", "center", "right"):
                    try:
                        renderable.add(template.format(cat=category, obj="book", tgt=destination))
                    except (KeyError, IndexError):
                        pass
    unrenderable = [t for t in shipped_tasks if t not in renderable]
    if unrenderable:
        _fail(
            "--assert-rendered-prompts: the contract hash moved AND the deployed prompts "
            f"moved with it. {len(unrenderable)} of {len(shipped_tasks)} task strings no "
            f"longer re-render from the live templates, e.g. {unrenderable[0]!r}. This is "
            "the drift the hash exists to catch — do not override it."
        )
    return {
        "contract_hash_diverged": True,
        "verified_instead": f"all {len(shipped_tasks)} dataset task strings re-render byte-identically",
        "phase_style_verified": phase_style,
        "category_words": words,
        "hash_problems": list(problems),
        "note": "the hash covers every phase-template family, so adding an unused family moves it without touching a deployed prompt",
    }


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
            f"Reconvert with convert/convert_jax_to_pytorch_lora_merged.py, or pass "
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
                f"    uv run convert/convert_jax_to_pytorch_lora_merged.py \\\n"
                f"        --checkpoint-dir {ckpt} --config-name {args.config_name}"
            )
        # A config.json written before the fields below were added leaves the robot
        # to guess slot count and LoRA range, and its guess is the 3-slot default.
        tcfg_path = torch_dir / "config.json"
        if not tcfg_path.is_file():
            _fail(f"{torch_dir} has model.safetensors but no config.json")
        tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
        model_precision = tcfg.get("precision", "unknown")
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

    # Which norm_stats did THIS run actually load? Three places can hold a file, and
    # they are not interchangeable -- shipping the wrong one denormalises every action.
    #
    #   1. the checkpoint's own assets/  -- written beside the weights by the training
    #      run itself, so it is a record, not a claim. Highest authority.
    #   2. the data config's `assets.assets_dir` -- what the loader was pointed at. An
    #      arm that shares another arm's assets (same corpus, different sampling) sets
    #      this and nothing lands under its own config name.
    #   3. assets_base_dir/<config_name>/ -- where compute_norm_stats.py writes, since
    #      it keys by config name and ignores assets_dir.
    #
    # The previous code looked only at 3, twice: the "assets_dir may be set on the data
    # config" fallback rebuilt the same path from args.config_name and could never
    # differ. An arm like `_ovs` therefore refused to export although its norm_stats
    # existed and were byte-identical to the arm it shares them with.
    _asset_cfg = getattr(train_cfg.data, "assets", None)
    _cands: list[tuple[str, Path]] = [
        ("checkpoint assets", ckpt / "assets" / (
            _asset_cfg.asset_id if _asset_cfg and _asset_cfg.asset_id else repo_id) / "norm_stats.json"),
    ]
    if _asset_cfg is not None and _asset_cfg.assets_dir:
        _cands.append(("data config assets_dir",
                       Path(_asset_cfg.assets_dir) / (_asset_cfg.asset_id or repo_id) / "norm_stats.json"))
    _cands.append(("assets_base_dir/<config>",
                   Path(train_cfg.assets_base_dir or "assets") / args.config_name / repo_id / "norm_stats.json"))
    _found = [(why, q) for why, q in _cands if q.is_file()]
    if not _found:
        _fail("no norm_stats found. Looked in:\n    "
              + "\n    ".join(f"{why}: {q}" for why, q in _cands)
              + "\n    Run compute_norm_stats.py, or point --config-name at the arm that owns them.")
    # Disagreement here is the failure this block exists to catch: it means the run
    # trained against one normalisation and the bundle would carry another.
    _digests = {hashlib.sha256(q.read_bytes()).hexdigest(): why for why, q in _found}
    if len(_digests) > 1:
        _fail("norm_stats DISAGREE between sources -- refusing to guess which one the "
              "run used:\n    "
              + "\n    ".join(f"{hashlib.sha256(q.read_bytes()).hexdigest()[:16]}  {why}: {q}"
                               for why, q in _found))
    norm = _found[0][1]
    print(f"    OK   norm_stats              {_found[0][0]}: {norm}"
          + (f"  ({len(_found)} sources agree)" if len(_found) > 1 else ""))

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
    contract_note = None
    if problems:
        hash_only = all("hash" in p for p in problems)
        if not (args.assert_rendered_prompts and hash_only):
            _fail("contract disagrees with the live config:\n    " + "\n    ".join(problems))
        # Only the digest moved. Decide it on the prompts themselves: re-render every
        # task string the dataset actually contains and require an exact match. A family
        # added after training moves the hash and changes nothing here; a drift in the
        # deployed family fails on the first string.
        contract_note = _verify_rendered_prompts(meta_dir, shipped_phase_style, problems)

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

    _XARM6_SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    model_precision = "unknown"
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

    # The two STEP 8 arms do NOT present the same interface to the executor, and nothing
    # in the weights says which one this is. `chunk_relative_actions` puts AbsoluteActions
    # on the output side, so such a policy hands over absolute joint targets and the
    # executor must add nothing; without it the output is a per-frame delta the executor
    # has to integrate. This was a hardcoded string until 2026-09-01 and therefore
    # described sgrel as frame-delta -- an executor believing it would have integrated
    # absolute joint angles. Derive it, and refuse rather than guess.
    _chunk_relative = getattr(train_cfg.data, "chunk_relative_actions", None)
    if not isinstance(_chunk_relative, bool):
        _fail(
            f"{args.config_name}: data.chunk_relative_actions is {_chunk_relative!r}. The "
            "action semantics cannot be guessed -- an executor that integrates absolute "
            "joint targets drives the arm through its own workspace."
        )
    # 계약 본문을 손으로 옮겨 적지 않는다. 철자가 갈라지면 게이트가 아무것도 안 잡는다.
    # (`make_contract_fixture.py` 가 fixture 를 찍을 때 쓰는 것과 같은 파일이다.)
    _schema_path = Path("docs/deploy/contract_2_1_0_schema.json")
    if not _schema_path.is_file():
        _fail(f"no action contract schema at {_schema_path} -- cannot emit a deploy contract")
    _schema = json.loads(_schema_path.read_text(encoding="utf-8"))
    _contract_action = copy.deepcopy(_schema["action"])
    _contract_action["internal_action_parameterization"] = (
        "chunk_relative" if _chunk_relative else "frame_delta"
    )
    # 🔴 `chunk_relative` 라는 이름만으로는 anchor-relative 오프셋인지 절대 관절각인지
    # 갈리지 않는다. 둘은 앵커만큼(실기에서 약 96도) 다르다. 우리 것은 후자다 --
    # DeltaActions/AbsoluteActions 쌍이 걸리면 출력 변환이 앵커를 되더해 절대각을 낸다.
    # fixture_2_1_0/case02 는 전자로 만들어져 있어서, 이름만 보고 구현하면 갈린다.
    _contract_action["joint_target_mode"] = "absolute" if _chunk_relative else "delta_per_frame"
    _contract_action["action_shape"] = [int(model.action_horizon), 7]
    # 스키마가 스스로 정한 허용값으로 우리 산출물을 검사한다.
    _allowed = _schema.get("_allowed_values", {})
    for _k, _vals in _allowed.items():
        if "." in _k:
            _a, _b = _k.split(".", 1)
            _got = _contract_action.get(_a, {}).get(_b)
        elif _k == "contract_version":
            _got = _schema["contract_version"]
        else:
            _got = _contract_action.get(_k)
        if _got is not None and _got not in _vals:
            _fail(f"contract field {_k}={_got!r} is not in the schema's allowed values {_vals}")
    _contract_version = _schema["contract_version"]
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
            # 2.1.0 계약 본문. 스키마 파일에서 그대로 가져온다 -- 필드 철자가 게이트다.
            **_contract_action,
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
    # `contract_version` 은 실행기가 major 로 게이트하는 자리다. 여기에는 배포 계약(2.1.0)이
    # 들어가야 하고, 프롬프트 계약(1.2.0)은 자기 이름을 갖는다. 한 이름에 두 계약을 담으면
    # 어느 쪽을 잰 건지 사후에 못 가른다.
    manifest["prompt_contract_version"] = manifest.get("contract_version")
    manifest["contract_version"] = _contract_version
    manifest["norm_stats_path_in_bundle"] = f"assets/{repo_id}/norm_stats.json"
    if contract_note is not None:
        manifest["prompt_contract_override"] = contract_note
    if not args.no_params:
        _qg_required = bool(getattr(model, "query_grounding", False))
        manifest["tensor_contract"] = _tensor_contract(
            torch_dir / "model.safetensors", qg_required=_qg_required)
        _n = len(manifest["tensor_contract"]["tensors"])
        print(f"    OK   tensor contract       {_n}/{10 if _qg_required else 1} required "
              f"tensors present"
              + ("" if _qg_required else "  (query_grounding=False — qg not applicable)"))
    manifest["train_config"] = args.config_name
    # The earlier hand-built manifest called the whole 984 "prefix_tokens". It is not --
    # 968 is the prefix and the remaining 16 are the action suffix. Name both.
    manifest["prefix_tokens"] = manifest["image_tokens"] + int(model.max_token_len)
    manifest["suffix_tokens"] = int(model.action_horizon)
    manifest["precision"] = model_precision
    if args.cag_omega is not None:
        cag = _build_cag_config(shipped_phase_style, tok, args.cag_omega, meta_dir)
        (out / "cag_config.json").write_text(
            json.dumps(cag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        manifest["bundle_entries"] = [*manifest["bundle_entries"], "cag_config.json"]
        manifest["guidance"] = {
            "guidance_scale": cag["guidance_scale"],
            "form": cag["form"],
            "config_in_bundle": "cag_config.json",
        }
        print(f"    OK   guidance              CAG omega={cag['guidance_scale']:g}, "
              f"neutral lengths equal for {len(cag['neutral_token_lengths'])} categories")
    # Which of the declared task strings the policy actually saw frames for.
    #
    # `tasks.jsonl` is the DECLARED vocabulary, not the observed one: the converter
    # registers every phase string its renderer produces for a category present in the
    # batch, whether or not a frame carries it. Measured 2026-11-05 on a corpus trimmed
    # at `insert_done`: 19 strings declared, "retract from the shelf" behind zero frames.
    # So a deployment gate comparing len(tasks.jsonl) passes while the policy has never
    # seen the string, and the weight fingerprint cannot see the difference either --
    # the strings are not in the weights. This block is what the gate has to read.
    tfc_path = meta_dir / "task_frame_counts.json"
    if tfc_path.is_file():
        _tfc = json.loads(tfc_path.read_text(encoding="utf-8"))
        manifest["task_frames"] = {
            "declared": _tfc["declared"],
            "with_frames": _tfc["with_frames"],
            "untrained": _tfc["empty"],
        }
        if _tfc["empty"]:
            print(f"    WARN task_frames           {_tfc['with_frames']}/{_tfc['declared']} "
                  f"trained; {len(_tfc['empty'])} string(s) have NO training frames:")
            for t in _tfc["empty"]:
                print(f"           {t!r}")
            print("         Shipped in tasks.jsonl and inside the contract hash, so a count\n"
                  "         gate passes. The executor must refuse to call the policy in a\n"
                  "         phase that renders one of these -- it is out-of-distribution input.")
        else:
            print(f"    OK   task_frames           {_tfc['with_frames']}/{_tfc['declared']} "
                  f"declared strings have training frames")
    else:
        manifest["task_frames"] = None
        print(f"    WARN task_frames           absent at {tfc_path}")
        print("         This dataset predates the sidecar. The bundle cannot tell the\n"
              "         executor which task strings were actually trained, so the only\n"
              "         available gate is the string COUNT -- which a zero-frame string\n"
              "         passes. Reconvert to emit meta/task_frame_counts.json.")
    manifest["bundle_entries"] = ["model.safetensors", "config.json",
                                  f"assets/{repo_id}/norm_stats.json", "manifest.json"]
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for extra in ("xarm6_context.json", "tasks.jsonl", "task_frame_counts.json"):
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
    #
    # The expectations are read from the contract this checkpoint TRAINED under -- the
    # dataset's `prompt_contract.json`, already loaded above as `shipped` -- not from
    # constants. They used to be the August deployment's values: three image slots with
    # the label camera third, sequence length 984, phase style "category". The MCP-era
    # configs are two-slot by design (at the insertion frame the label view contains no
    # arm and no gripper, so it costs 256 tokens to show the policy a word it has already
    # been told -- see `pi05_xarm6_planner_nov` in config.py), their sequence is 728, and their
    # phase style is "destination". Against the old constants every bundle of this
    # generation is refused, and the refusal says nothing true. What must agree is the
    # bundle and its own contract, which is what these rows assert; the hardcoded
    # 3-slot ordering check is kept, but only where three slots are actually declared.
    _shipped_slots = tuple(shipped.get("image_keys") or _XARM6_SLOTS)
    _shipped_tok = shipped.get("tokenizer") or {}
    _rows = [
        ("image slots", tuple(model.image_keys), _shipped_slots),
        ("discrete_state_input", bool(model.discrete_state_input),
         bool(_shipped_tok.get("discrete_state_input", True))),
        ("max_token_len", int(model.max_token_len),
         int(_shipped_tok.get("max_token_len", 200))),
        ("action_dim", int(model.action_dim), int(shipped.get("action_dim") or 32)),
        ("action_horizon", int(model.action_horizon),
         int(shipped.get("action_horizon") or 16)),
        ("sequence length", 256 * len(model.image_keys) + int(model.max_token_len)
         + int(model.action_horizon),
         int(shipped.get("total_sequence_length")
             or (256 * len(_shipped_slots) + int(_shipped_tok.get("max_token_len", 200))
                 + int(shipped.get("action_horizon") or 16)))),
        ("phase style", shipped_phase_style, shipped.get("phase_style") or "category"),
        ("norm_stats keys", tuple(sorted(json.loads(
            (ns_dir / "norm_stats.json").read_text())["norm_stats"])), ("actions", "state")),
    ]
    if len(_shipped_slots) > 2:
        # Positional names: a tree that orders them differently serves a working model
        # perfectly wrong inputs. Only meaningful when a third slot exists.
        _rows.insert(1, ("label slot is 3rd",
                         model.image_keys[2] if len(model.image_keys) > 2 else None,
                         "right_wrist_0_rgb"))
    print("\n  contract:")
    for label, got, want in _rows:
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
    print("  1. install the SAME scene_text_prompt version (pip install <training-repo>/examples/xarm6/scene_text_prompt)")
    print("  2. compare the rendered prompt strings against meta/tasks.jsonl, and the")
    print("     plaintext manifest values (rig_layout, tokenizer.discrete_state_input).")
    print("     Do NOT compare prompt_contract_hash across machines: the payloads are")
    print("     assembled independently and never agree. That hash is for this repo's")
    print("     own export-time check, where both sides come from the same package.")
    print("  3. target_shelf is NOT pinned here. Signs get shuffled, so read the live")
    print("     layout and reverse-index it; reference_layout is a default, not truth")


if __name__ == "__main__":
    main(tyro.cli(Args))
