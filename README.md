# peft-lora-fold

Export a LoRA-fine-tuned π0 / π0.5 checkpoint from JAX ([openpi](https://github.com/Physical-Intelligence/openpi))
to a single PyTorch `model.safetensors` for on-device inference, with every adapter folded
into its base weight — and refuse to produce a bundle when that fold is not exact.

Used by both papers:

| Paper | Training repository | Tag here |
|---|---|---|
| Layer-Selective PEFT of Pi-Zero VLA for Trajectory Prediction and Control on Cross-Embodiment Robot Arms (KCI 2026, 31(11)) | [`layer-selective-peft-vla`](https://github.com/Kyle-Riss/layer-selective-peft-vla) | `paper1-kci2026` |
| Decision-Window Oversampling for Scene-Text Grounding Vision-Language-Action Policies | [`decision-window-oversampling-vla`](https://github.com/Kyle-Riss/decision-window-oversampling-vla) | `paper2-dwo` |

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
| `tests/lora_fold_property_test.py`, `tests/lora_fold_topology_test.py` | Fold rule checked on random tensors and on reduction structures openpi does not contain |
| `bundle/export_bundle.py` | Deployment bundle (`model.safetensors`, `config.json`, `norm_stats.json`, `manifest.json`) with the prompt contract checked against the dataset |
| `onnx/` | ONNX / TensorRT export of the prefix and denoise engines, with equivalence gates |
| `docs/DEPLOYMENT_FIDELITY_LOG.md` | Record of the deployment defects these checks were added for |

## Install

The converter imports openpi's model and config code, so it runs inside the environment of the
training repository that produced the checkpoint:

```bash
git clone https://github.com/Kyle-Riss/layer-selective-peft-vla.git        # paper 1
# or
git clone https://github.com/Kyle-Riss/decision-window-oversampling-vla.git  # paper 2
cd <that repository> && GIT_LFS_SKIP_SMUDGE=1 uv sync
git clone https://github.com/Kyle-Riss/peft-lora-fold.git ../peft-lora-fold
```

Folding with runtime branches (`--attn-vec-runtime`) changes `models_pytorch`; the inference
repository must then load the matching `models_pytorch`. With the default (exact fold) the
bundle loads against stock attention.

## Use

```bash
# Paper 1 — Dobot Magician E6 (config pi05_magician_e6_lspeft, formerly pi05_e6_v23_lora)
uv run ../peft-lora-fold/convert/convert_jax_to_pytorch_lora_merged.py \
    --checkpoint-dir checkpoints/pi05_magician_e6_lspeft/<exp>/19999 \
    --config-name pi05_magician_e6_lspeft --output-path <out_dir>

# Paper 2 — xArm6: convert, then assemble and check the deployment bundle
uv run ../peft-lora-fold/bundle/export_bundle.py \
    --config-name pi05_xarm6_dwo --exp-name <exp> --step 24000 --out <bundle_dir>

# Fold-rule tests
uv run ../peft-lora-fold/tests/lora_fold_property_test.py
uv run ../peft-lora-fold/tests/lora_fold_topology_test.py
```

History is preserved from the training repository (`git log --follow` works per file).
Commit messages written before the split refer to the xArm6 study as **E7**.

## License

Apache-2.0. `convert/convert_jax_model_to_pytorch.py` is from openpi (Physical Intelligence);
see `NOTICE`.
