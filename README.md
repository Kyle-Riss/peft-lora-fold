# peft-lora-fold

Export a LoRA-fine-tuned π0 / π0.5 checkpoint from JAX ([openpi](https://github.com/Physical-Intelligence/openpi))
to a single PyTorch `model.safetensors` for on-device inference, with every adapter folded
into its base weight — and refuse to produce a bundle when that fold is not exact.

This is the code of the paper

> **Detecting and Correcting Silent LoRA Merge Defects in Cross-Framework VLA Deployment via Equation-Derived Lowering**  
> Yubeen Ha, In-Yeop Choi — ICCR 2026 · [PDF](https://ma-vla.github.io/assets/documents/iccr-2026-lora-merge-defects.pdf)

which formalises the orphan-axis condition, derives the runtime-equivalent fold from the einsum
equation, and adds the fail-closed parity gate implemented here.

The same converter exports the checkpoints of

> **Layer-Selective PEFT of Pi-Zero VLA for Trajectory Prediction and Control on Cross-Embodiment Robot Arms**  
> Journal of the Korea Society of Computer and Information (JKSCI) 31(11), 167–180, 2026 ·
> training repository [`layer-selective-peft-vla`](https://github.com/Kyle-Riss/layer-selective-peft-vla)

## Why folding needs care

The fold `W' = W + scale · (A ⊗ B)` is not one formula: each adapter site has its own einsum
equation, and the right contraction follows from that equation. Two sites are easy to get wrong:

- **Head-coupled attention output** (`attn_vec_einsum`, `BTNH,NHD->BTD`): the adapter's `A`
  carries the head axis `N` but `B` does not. The correct fold sums `B`'s contribution over
  that orphan axis; copying it per head silently scales the update by `N`.
- **Prefix (PaliGemma LLM) adapters**: once LoRA is applied to the language prefix as well as
  the action expert, those sites must be listed too. Unlisted adapters used to be dropped with
  a warning; they are now a hard error.

`convert/convert_jax_to_pytorch_lora_merged.py` derives each fold from its equation, checks
runtime-adapter vs merged-weight parity on every site, raises if any LLM LoRA tensor is left
unfolded, and records the per-site rule in the bundle metadata (`attn_vec_merge_sites`).
Vision-tower LoRA stays as a runtime branch (the PyTorch model has slots for it).

## Layout

| Path | Contents |
|---|---|
| `convert/convert_jax_to_pytorch_lora_merged.py` | JAX → PyTorch with LoRA folded (main entry point) |
| `convert/convert_jax_model_to_pytorch.py` | openpi's base converter, used for the weight slicing |
| `tests/` | Fold rule checked on random tensors (`property`), on reduction structures openpi does not contain (`topology`), against the proposition as written (`proposition`), against other fold rules (`baselines`) and on other projects' lowerings (`external`) |
| `experiments/` | Scripts behind the ICCR paper's numbers and figures; see [Experiments](#experiments) |
| `experiments/ledger/` | `numbers_ledger.json` (every number the paper quotes, with provenance) and the tables generated from it |
| `experiments/supplementary/` | Standalone fold checker and the survey of other projects' LoRA lowerings |
| `docs/LORA_FOLD_PROPOSITION.md` | The orphan-axis condition and the derived fold, stated and proved |
| `bundle/export_bundle.py` | Deployment bundle (`model.safetensors`, `config.json`, `norm_stats.json`, `manifest.json`) with the prompt contract checked against the dataset |
| `onnx/` | ONNX export of the prefix and denoise engines, with equivalence gates and an engine manifest; see [`onnx/README.md`](onnx/README.md) |
| `docs/DEPLOYMENT_FIDELITY_LOG.md` | Record of the deployment defects these checks were added for |

## Install

The converter imports openpi's model and config code, so it runs inside the environment of the
training repository that produced the checkpoint. Two training repositories are involved:

| Training repository | Provides | Needed for |
|---|---|---|
| [`layer-selective-peft-vla`](https://github.com/Kyle-Riss/layer-selective-peft-vla) (public) | stock openpi plus the Dobot E6 configs | `tests/`, the converter on E6 checkpoints, `experiments/supplementary/` |
| `semantic-label-grounding-vla` (the xArm6 study) | the xArm6 configs (`pi05_xarm6_grounded_lora`, `pi05_e6_v23_dsi`, `pi05_e6_v51_dsi_valcurve`), `attn_vec_lora_runtime`, `policy_config.build_transform_lists`, `PI0Pytorch._encode_prefix` | `onnx/`, `bundle/`, and the `experiments/` scripts that load an xArm6 config or a runtime-adapter bundle |

```bash
git clone https://github.com/Kyle-Riss/layer-selective-peft-vla.git
cd layer-selective-peft-vla && GIT_LFS_SKIP_SMUDGE=1 uv sync
git clone https://github.com/Kyle-Riss/peft-lora-fold.git ../peft-lora-fold
```

The fold rule is derived from the equation by `make_lora_eqns`, `orphan_axes` and
`standard_merge_safe` in `convert/lora_axes.py`. They are pure string operations on the einsum
equation, so any openpi checkout works, including the unpatched public one.

Folding with runtime branches (`--attn-vec-runtime`) changes `models_pytorch`; the inference
repository must then load the matching `models_pytorch`. With the default (exact fold) the
bundle loads against stock attention.

## Use

```bash
# Dobot Magician E6 (JKSCI paper; config pi05_magician_e6_lspeft, formerly pi05_e6_v23_lora).
# --no-contract: these checkpoints predate the camera_role tensor that the xArm6 deployment
# contract requires; without it the converter refuses and says so.
uv run ../peft-lora-fold/convert/convert_jax_to_pytorch_lora_merged.py \
    --checkpoint-dir checkpoints/pi05_magician_e6_lspeft/<exp>/19999 \
    --config-name pi05_magician_e6_lspeft --output-path <out_dir> --no-contract

# Convert, then assemble and check a deployment bundle
uv run ../peft-lora-fold/bundle/export_bundle.py \
    --config-name <config> --exp-name <exp> --step <step> --out <bundle_dir>

# Fold-rule tests (run from the root of this repository, inside the openpi environment)
cd ../peft-lora-fold
python tests/lora_fold_property_test.py
python tests/lora_fold_topology_test.py
python tests/lora_fold_proposition_test.py
python tests/lora_fold_baselines_test.py
python tests/lora_fold_external_test.py
```

The tests are scripts, not pytest modules: each prints its table and ends with the number of
rows where prediction and measurement disagree, which should be 0. They do not set a failing
exit code. They need no GPU, checkpoint or dataset (CPU JAX is enough).

## Experiments

`experiments/` holds the scripts behind the ICCR paper. They resolve their paths through
`experiments/_paths.py`, which reads three environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `PLF_WORK` | working directory for bundles, activation dumps, figures and regenerated tables | `experiments/out` |
| `PLF_ARCHIVE` | archived checkpoints and bundles | `$PLF_WORK` |
| `OPENPI_REPO` | training repository whose `src/` provides openpi | `../semantic-label-grounding-vla` |

```bash
export OPENPI_REPO=/path/to/training-repo PLF_WORK=/path/to/work
python experiments/check_theorem1d.py                   # closed form, no data
python experiments/supplementary/lora_fold_checker.py   # standalone, numpy only
python experiments/make_tables.py                       # paper tables from the committed ledger
python experiments/check_ledger.py --strict experiments/ledger/paper_tables_from_ledger.md
                                                        # tagged numbers vs the ledger (123 verified)
```

Most other scripts measure trained checkpoints, converted bundles or recorded activations,
which are not distributed with this repository; they expect them under `$PLF_WORK` /
`$PLF_ARCHIVE` and stop with a missing-file error otherwise. Several need a GPU.

The scripts were written in the training repository and moved here. Provenance recorded
before the move still uses the old locations and names: `numbers_ledger.json` lists
`examples/e7/<script>.py` (now `experiments/<script>.py`), its `repo_commit` and the
`git_commit` in engine manifests are commits of the training repository, and **E7** is the
xArm6 study (raw files `e7_*.json`, bundles `e7_bundle_v1{,_fixed,_merged}`, which the scripts
now expect as `$PLF_WORK/xarm6_bundle_v1{,_fixed,_merged}`).

## License

Apache-2.0. `convert/convert_jax_model_to_pytorch.py` is from openpi (Physical Intelligence);
see `NOTICE`.
