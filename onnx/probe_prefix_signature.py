"""엔진 A(_encode_prefix)의 실제 텐서 시그니처를 찍는다. export 래퍼를 짜려면 이게 먼저다."""
import dataclasses, os, pathlib, numpy as np, torch
import openpi.training.config as _config
import openpi.policies.policy_config as _policy_config
import openpi.models.model as _model

BUNDLE = pathlib.Path(os.environ.get("PLF_WORK", ".")) / "xarm6_bundle_v1_merged"   # derived fold
cfg = _config.get_config("pi05_xarm6_grounded_lora")
cfg = dataclasses.replace(cfg, model=dataclasses.replace(
    cfg.model, attn_vec_lora_runtime=False, pytorch_compile_mode=None))
policy = _policy_config.create_trained_policy(cfg, BUNDLE)
m = policy._model                                                  # noqa: SLF001
print("  모델 타입:", type(m).__name__, "| pytorch:", policy._is_pytorch_model)  # noqa: SLF001

obs = {"observation/exterior_image_1_left": np.zeros((224,224,3), np.uint8),
       "observation/exterior_image_2_left": np.zeros((224,224,3), np.uint8),
       "observation/label_image":           np.zeros((224,224,3), np.uint8),
       "observation/state": np.zeros((7,), np.float32),
       "prompt": "carry the science book to the appropriate shelf"}
inputs = policy._input_transform(dict(obs))                        # noqa: SLF001
dev = policy._pytorch_device                                       # noqa: SLF001
import jax
inputs = jax.tree.map(lambda x: torch.from_numpy(np.asarray(x)).to(dev)[None, ...], inputs)
o = _model.Observation.from_dict(inputs)

with torch.no_grad():
    images, img_masks, lang_tokens, lang_masks, state = m._preprocess_observation(o, train=False)  # noqa: SLF001
    print(f"\n  _preprocess_observation 출력")
    print(f"    images       {type(images).__name__} len={len(images)} "
          f"각 {tuple(images[0].shape)} {images[0].dtype}")
    print(f"    img_masks    {type(img_masks).__name__} len={len(img_masks)} 각 {tuple(img_masks[0].shape)}")
    print(f"    lang_tokens  {tuple(lang_tokens.shape)} {lang_tokens.dtype}")
    print(f"    lang_masks   {tuple(lang_masks.shape)} {lang_masks.dtype}")
    print(f"    state        {tuple(state.shape)} {state.dtype}")

    pkv, ppm = m._encode_prefix(images, img_masks, lang_tokens, lang_masks)   # noqa: SLF001
    print(f"\n  _encode_prefix 출력")
    print(f"    past_key_values  {type(pkv).__name__}")
    try:
        L = len(pkv); print(f"      층 {L}")
        k, v = (pkv[0] if isinstance(pkv[0], tuple) else (pkv.layers[0].keys, pkv.layers[0].values))
        print(f"      K {tuple(k.shape)} {k.dtype}   V {tuple(v.shape)} {v.dtype}")
    except Exception as e:
        print(f"      🔴 언팩 실패 {type(e).__name__}: {e}  → attrs {[a for a in dir(pkv) if not a.startswith('_')][:12]}")
    print(f"    prefix_pad_masks {tuple(ppm.shape)} {ppm.dtype}")
