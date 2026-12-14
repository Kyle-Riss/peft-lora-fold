"""재현도 — 변환본이 원본의 **행동**을 얼마나 되살리는가. parity 가 아니다.

왜 따로 필요한가:
  게이트의 rel 은 (16 스텝 × 7 관절) 덩어리를 하나로 뭉갠다. 한 관절이 터져도 노름에 묻힌다.
  그리고 난수 이미지는 분포 밖이라 실제 태스크에서의 재현도를 말하지 않는다.
  여기서는 **실제 프레임**으로, **관절별**로, **도 단위**로, **꼬리**까지 본다.
  action 이 `[dj1..dj6, gripper_abs]` — 관절 **delta** 이므로 청크 안에서 누적되는 각도도 본다.

🔴 눈금이 핵심이다. `ordinary`(결함 fold)를 팔로 같이 돌린다. §4.9 가 이미
   runtime 대비 rel 0.7398 · cos 0.83069 · max|Δ| 2.2718° 로 적어둔 **"6축이 전부 틀린다"**
   의 눈금이다. 그 눈금 없이 1e-06 을 보면 작은지 큰지 말할 수 없다.

기준(reference)은 **runtime** — 어댑터가 그래프에 남아 JAX 와 같은 방식으로 평가되는 유일한
팔이고, §4.9 가 쓴 기준과 같다. 모든 팔이 같은 입력·같은 노이즈를 받는다.

⚠️ §4.9 의 "chunk당 |Δ|(°)" 열은 산출 스크립트를 저장소에서 찾지 못해 정의를 복원할 수
   없었다. 그래서 재현하지 않는다. rel · cos · max|Δ|(°) 는 정의가 분명해 그대로 비교된다.
"""
import gc
import io
import json
import pathlib
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image

import jax
import openpi.models.model as _model
import openpi.policies.policy_config as _policy_config

import _arms

ARM = _arms.get(sys.argv[1] if len(sys.argv) > 1 else "e7")
N_FRAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 12
NUM_STEPS = 10                       # 배포 기본값 (pi0_pytorch.sample_actions)
JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6", "grip"]

# ── 실제 프레임 ────────────────────────────────────────────────────────────
tasks = {json.loads(l)["task_index"]: json.loads(l)["task"]
         for l in open(ARM.dataset / "meta/tasks.jsonl", encoding="utf-8")}
eps = sorted((ARM.dataset / "data").rglob("episode_*.parquet"))
rng = np.random.RandomState(0)
picks = []
for e in rng.choice(len(eps), size=min(N_FRAMES, len(eps)), replace=False):
    df = pd.read_parquet(eps[e])
    picks.append(df.iloc[int(rng.randint(0, max(len(df) - 16, 1)))])
print(f"  arm={ARM.name}  실제 프레임 {len(picks)} / 에피소드 {len(eps)} (seed 0)  "
      f"num_steps={NUM_STEPS}", flush=True)


def png(cell):
    return np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"), np.uint8)


def raw_obs(row):
    d = {"observation/exterior_image_1_left": png(row["exterior_image_1_left"]),
         "observation/exterior_image_2_left": png(row["exterior_image_2_left"]),
         "observation/state": np.asarray(row["state"], np.float32),
         "prompt": tasks[int(row["task_index"])]}
    if ARM.label_image:
        d["observation/label_image"] = png(row["label_image"])
    return d


cfg = ARM.config()
H, AD = cfg.model.action_horizon, cfg.model.action_dim
NOISE = [np.random.RandomState(1000 + k).standard_normal((H, AD)).astype(np.float32)
         for k in range(len(picks))]


def to_obs(inp):
    return _model.Observation.from_dict(jax.tree.map(
        lambda x: torch.from_numpy(np.asarray(x))[None, ...], inp))


def run_bundle(bundle, *, cast_fp32, runtime_adapter):
    """번들 하나를 올려 모든 프레임을 돌리고 도 단위 (N,16,7) 로 돌려준다. 끝나면 내린다."""
    import dataclasses
    c = dataclasses.replace(cfg, model=dataclasses.replace(
        cfg.model, attn_vec_lora_runtime=runtime_adapter))
    pol = _policy_config.create_trained_policy(c, bundle)
    tf_in, tf_out = pol._input_transform, pol._output_transform      # noqa: SLF001
    mm = pol._model.cpu().eval()                                     # noqa: SLF001
    if cast_fp32:
        mm = mm.float()
    out = []
    for k, row in enumerate(picks):
        inp = tf_in(dict(raw_obs(row)))
        with torch.no_grad():
            a = mm.sample_actions("cpu", to_obs(inp),
                                  noise=torch.from_numpy(NOISE[k])[None, ...].float(),
                                  num_steps=NUM_STEPS)
        out.append(np.asarray(tf_out({"state": np.asarray(inp["state"]),
                                      "actions": np.asarray(a, np.float32)[0]})["actions"],
                              np.float64))
    del pol, mm
    gc.collect()
    return np.stack(out)


def run_onnx():
    pol = _policy_config.create_trained_policy(ARM.config(), ARM.bundle)
    tf_in, tf_out = pol._input_transform, pol._output_transform      # noqa: SLF001
    mm = pol._model.float().cpu().eval()                             # noqa: SLF001
    sA = ort.InferenceSession(str(ARM.onnx_dir / "prefix_a.onnx"), providers=["CPUExecutionProvider"])
    sB = ort.InferenceSession(str(ARM.onnx_dir / "denoise_b.onnx"), providers=["CPUExecutionProvider"])
    nA, nB = {i.name for i in sA.get_inputs()}, {i.name for i in sB.get_inputs()}
    out = []
    for k, row in enumerate(picks):
        inp = tf_in(dict(raw_obs(row)))
        with torch.no_grad():
            imgs, mks, lt, lm, _ = mm._preprocess_observation(to_obs(inp), train=False)  # noqa: SLF001
        feedA = {"img0": imgs[0].float().numpy(), "img1": imgs[1].float().numpy(),
                 "img2": imgs[2].float().numpy(), "mask0": mks[0].numpy(),
                 "mask1": mks[1].numpy(), "mask2": mks[2].numpy(),
                 "lang_tokens": lt.numpy(), "lang_masks": lm.numpy()}
        assert set(feedA) == nA
        K, V, ppm = sA.run(["K", "V", "prefix_pad_masks"], feedA)
        x_t = NOISE[k][None, ...].astype(np.float32); dt = -1.0 / NUM_STEPS; t = 1.0
        while t >= -dt / 2:
            feedB = {"prefix_pad_masks": ppm, "K": K, "V": V, "x_t": x_t,
                     "timestep": np.array([t], np.float32)}
            assert set(feedB) == nB
            x_t = x_t + dt * sB.run(["v_t"], feedB)[0]
            t += dt
        out.append(np.asarray(tf_out({"state": np.asarray(inp["state"]),
                                      "actions": x_t[0]})["actions"], np.float64))
    del pol, mm, sA, sB
    gc.collect()
    return np.stack(out)


# ── 팔들 ───────────────────────────────────────────────────────────────────
ARMS_TO_RUN = [("runtime", lambda: run_bundle(ARM.runtime_bundle, cast_fp32=False, runtime_adapter=True))]
if ARM.ordinary_bundle is not None:
    ARMS_TO_RUN.append(("ordinary  🔴눈금", lambda: run_bundle(ARM.ordinary_bundle, cast_fp32=False, runtime_adapter=False)))
ARMS_TO_RUN += [
    ("derived",      lambda: run_bundle(ARM.bundle, cast_fp32=False, runtime_adapter=False)),
    ("derived_fp32", lambda: run_bundle(ARM.bundle, cast_fp32=True,  runtime_adapter=False)),
    ("onnx_fp32",    run_onnx),
]

R = {}
for nm, fn in ARMS_TO_RUN:
    print(f"  … {nm}", flush=True)
    R[nm] = fn()
print("  … runtime 재실행 (음성 대조)", flush=True)
NEG = float(np.abs(run_bundle(ARM.runtime_bundle, cast_fp32=False, runtime_adapter=True)
                   - R["runtime"]).max())

# ── 보고 ───────────────────────────────────────────────────────────────────
ref = R["runtime"]
print(f"\n  기준 = runtime (§4.9 와 같은 기준).  단위 °.  N={len(picks)} 프레임 × 16 스텝")
print(f"\n  {'팔':<18}{'rel':>10}{'cos':>10}{'max|Δ|°':>10}{'평균|Δ|°':>10}")
for nm in R:
    d = R[nm] - ref
    rel = float(np.linalg.norm(d) / max(np.linalg.norm(ref), 1e-12))
    cos = float((R[nm] * ref).sum() /
                max(np.linalg.norm(R[nm]) * np.linalg.norm(ref), 1e-12))
    print(f"  {nm:<18}{rel:>10.4f}{cos:>10.5f}{np.abs(d).max():>10.4f}{np.abs(d).mean():>10.4f}")

for nm in R:
    if nm == "runtime":
        continue
    d = R[nm] - ref                                     # (N,16,7) 도
    cum = d[:, :, :].cumsum(axis=1)                     # delta 누적
    print(f"\n  ── {nm}  관절별 (기준 runtime, °) ──")
    print(f"  {'관절':<6}{'평균|Δ|':>10}{'p95':>10}{'최대':>10}{'청크끝 누적 최대':>18}"
          f"{'참고 |동작|평균':>16}")
    for j, n in enumerate(JOINTS):
        print(f"  {n:<6}{np.abs(d[..., j]).mean():>10.4f}"
              f"{np.percentile(np.abs(d[..., j]), 95):>10.4f}"
              f"{np.abs(d[..., j]).max():>10.4f}"
              f"{np.abs(cum[:, -1, j]).max():>18.4f}"
              f"{np.abs(ref[..., j]).mean():>16.4f}")

print(f"\n  음성 대조 — runtime 재실행: {NEG:.3e} °   0 이어야 한다")
