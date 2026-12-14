# ONNX export and its gates

This directory lowers a converted PyTorch bundle (from `convert/`) to ONNX and checks every
step against PyTorch. It is the second instance of the same boundary the paper studies: a
model leaves one framework for another, and nothing structural proves that it computes the
same function. The ICCR paper leaves ONNX and TensorRT to future work (Section VII); this
is the code that work starts from. The record of what was found along the way is
`docs/DEPLOYMENT_FIDELITY_LOG.md` §13 (in Korean).

## What is exported

The policy is split into two engines; the flow-matching loop stays on the host.

| Engine | File | Inputs | Outputs |
|---|---|---|---|
| A — prefix | `prefix_a.onnx` | `img0..2` (1,3,224,224) f32, `mask0..2`, `lang_tokens` (1,200) i64, `lang_masks` | `K`, `V`, `prefix_pad_masks` |
| B — one denoise step | `denoise_b.onnx` | `prefix_pad_masks`, `K`, `V`, `x_t`, `timestep` | `v_t` |

Export is on CPU in float32, opset 17, `dynamo=False`. Weights go to external-data files
next to the graph (632 files, about 11 GB for one arm), so each arm has its own directory.

## Arms

`_arms.py` is the only place that names bundles, configs and datasets; every script takes an
arm name as its first argument.

| Arm | Config | Bundle under | Fold |
|---|---|---|---|
| `e7` | `pi05_xarm6_grounded_lora` | `$PLF_WORK/xarm6_bundle_v1_merged` | derived |
| `xarm6_ordinary` | same | `$PLF_WORK/xarm6_bundle_v1` | ordinary (the shipped defective bundle) |
| `xarm6_runtime` | same | `$PLF_WORK/xarm6_bundle_v1_fixed` | adapter kept as a runtime branch |
| `e6`, `e6_ordinary`, `e6_runtime` | `pi05_e6_v23_dsi` | `$OPENPI_REPO/checkpoints/pi05_e6_v23_dsi/e6_dsi_v1/19999_pytorch_{derived,ordinary,lora_merged}` | derived / ordinary / runtime |
| `e6_v51`, `e6_v51_ordinary`, `e6_v51_runtime` | `pi05_e6_v51_dsi_valcurve` | `$OPENPI_REPO/checkpoints/pi05_e6_v51_dsi_valcurve/e6_dsi_valcurve_v51/19999_pytorch_{bundle,ordinary,runtime}` | derived / ordinary / runtime |

Engines are written to `$ONNX_ROOT/<arm>/` (default `$PLF_WORK/onnx/<arm>/`).

## Environment

- Training repository `semantic-label-grounding-vla` on `PYTHONPATH` (its `src/`): the
  configs above, `attn_vec_lora_runtime`, `PI0Pytorch._encode_prefix` and
  `policy_config.build_transform_lists` are not in stock openpi.
- `onnx` and `onnxruntime` added on top of that environment without changing its lock file:
  `uv run --with onnx --with onnxruntime python onnx/<script>.py <arm>`.
  The archived engines were made with onnx 1.23.2, onnxruntime 1.31.0, torch 2.7.1+cu126
  (recorded in each `engine_manifest.json`).
- No GPU is needed; export and every gate run on CPU in float32.
- `tensorrt` only for `probe_trt_builder.py`.

## Steps

Run from the root of this repository with `PLF_WORK` (and, for the E6 arms, `OPENPI_REPO`) set.

```bash
# 0. Bundles (convert/, experiments/). Derived and runtime come from the converter;
#    the ordinary arm is rebuilt from the checkpoint, never by patching a derived bundle.
uv run convert/convert_jax_to_pytorch_lora_merged.py --checkpoint-dir <ckpt> --config-name <cfg> --output-path <derived>
uv run convert/convert_jax_to_pytorch_lora_merged.py --checkpoint-dir <ckpt> --config-name <cfg> --output-path <runtime> --attn-vec-runtime
uv run experiments/build_control_arm.py --checkpoint-dir <ckpt> --source <derived> --out <ordinary>

# 1. Engine A, then its gate (same prompt, and prompts of a different token length)
python onnx/export_prefix_engine.py <arm>
python onnx/gate_prefix_engine.py   <arm>

# 2. Engine B; gates itself (same input, another prompt, another timestep),
#    then writes engine_manifest.json
python onnx/export_denoise_engine.py <arm>

# 3. End to end: engines + host Euler loop vs CPU float32 PyTorch sample_actions, 1/2/10 steps
python onnx/gate_end_to_end.py <arm>

# 4. The rung the ONNX gate leaves out: shipped mixed-precision bundle vs its float32 self
python onnx/gate_precision_rung.py <arm>

# 5. Serving contract: OnnxPolicy (transforms + preprocessing + host loop) vs PyTorch Policy
python onnx/gate_onnx_policy.py <arm>

# 6. Startup gate must refuse a mismatched engine/bundle pair (exits 1 if it does not)
python onnx/gate_startup_negative.py

# 7. Behaviour on real frames, per joint, in degrees, with the ordinary arm as the scale
python onnx/measure_reproduction.py <arm>

# Re-stamp an engine directory (refuses if onnx/ or the converter differ from HEAD,
# or the training repository's src/openpi export paths differ from its HEAD)
python onnx/stamp_engine_manifest.py <arm> [--allow-dirty]
```

`probe_prefix_signature.py`, `probe_bundle_dtype.py` and `probe_trt_builder.py` are the
diagnostics run before the export wrappers were written; they are not part of the path.

**Verdicts.** Except for `gate_startup_negative.py` and the dirty-tree refusal in
`stamp_engine_manifest.py`, the gates print relative errors and a negative control
(the same input twice, which must give 0) and do not set an exit code. The recorded floor
is ~1e-7 to ~1e-5 for the engines and the end-to-end loop (`DEPLOYMENT_FIDELITY_LOG.md`
§13.7, §13.11, §13.17, §13.19).

**What an engine manifest proves.** `engine_manifest.json` records the sha256 of each graph,
a tree hash of the external data, and the sha256 of the source bundle's `model.safetensors`
computed from the file, not copied from the bundle's own manifest. Engine A's graph is
byte-identical across fold variants and its weights do not contain the defective operator,
so only the source-bundle hash tells a derived engine from an ordinary one (§13.18). The
serving side (`onnx_policy.py`) refuses to start when that hash does not match the bundle
it is given.

## Not in this repository

| Needed for | What | Where it lives |
|---|---|---|
| every step | the training repository `semantic-label-grounding-vla` | GitHub, private at the time of writing |
| E7 arms | JAX checkpoint `pi05_xarm6_grounded_lora/xarm6_grounded_v1/19999`, and the bundles built from it (`xarm6_bundle_v1*`, archived as `e7_bundle_v1*`) | not distributed |
| E6 arms | JAX checkpoints and bundles for `pi05_e6_v23_dsi` and `pi05_e6_v51_dsi_valcurve` | not distributed |
| `measure_reproduction.py` | LeRobot datasets: xArm6 book task v4 (`xarm6_books_v4`, archived as `e7_books_v4`) and `Kyle-Riss/dobot_e6_pick_place_orange_v16` | the E6 dataset is on Hugging Face; the xArm6 v4 corpus is not distributed |
| reuse instead of re-export | archived engines (`e6_v51`, `e6_v51_ordinary`, earlier `e6*`/`e7`/`xarm6_ordinary` sets) | not distributed |
| TensorRT | engine build from these ONNX graphs, the `.meta.json` build sidecar, and on-device accuracy and latency | Jetson-side inference repository; not here |
| the latency table (paper Table IV) | timing harness | not in this repository |

The `git_commit` in the archived engine manifests and the ledger's `repo_commit` refer to
the training repository's history at the time, not to this repository.
