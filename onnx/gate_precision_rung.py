"""변환 사다리의 `derived` ↔ `derived_fp32` 칸. **정밀도 하나만** 다르게 둔다.

왜 이 칸이 따로 필요한가:
  gate_end_to_end.py 는 기준을 CPU·fp32 PyTorch 로 잡았다. 그건 `derived_fp32` arm 그
  자체다. 즉 그 arm 을 기준으로 쓰기만 하고, **실제 출하되는 번들**(혼합 정밀도)과의
  간격은 한 번도 재지 않았다. 그 칸이 비면 ONNX 숫자가 배포 구성과 이어지지 않는다.

설계:
  가중치를 한 번만 로드하고 **제자리에서** fp32 로 올린다 → 두 arm 의 가중치가 같은
  텐서에서 나왔음이 보장된다(기준이 이동하지 않는다는 근거).
  기준 = derived_fp32.  rel = ‖derived − derived_fp32‖ / ‖derived_fp32‖.
  이 방향이라야 derived → derived_fp32 → onnx_fp32 가 한 사다리로 이어진다.

  장치는 CPU — gate_end_to_end.py 와 같은 조건이라야 두 칸의 숫자가 합쳐진다.
  입력·시드·step 수도 그 스크립트와 **같은 값**을 쓴다.
"""
import collections
import sys

import numpy as np
import torch

import openpi.policies.policy_config as _policy_config

import _arms

ARM = _arms.get(sys.argv[1] if len(sys.argv) > 1 else "e7")
print(f"  arm={ARM.name}  config={ARM.config_name}  bundle={ARM.bundle.name}", flush=True)
cfg = ARM.config()
H, AD = cfg.model.action_horizon, cfg.model.action_dim

policy = _policy_config.create_trained_policy(cfg, ARM.bundle)
tf = policy._input_transform                                             # noqa: SLF001
m = policy._model.cpu().eval()                                           # noqa: SLF001  캐스팅은 아직 안 한다

import jax  # noqa: E402

import openpi.models.model as _model  # noqa: E402


def dtypes(mod):
    c = collections.Counter(str(t.dtype) for t in mod.parameters())
    return dict(sorted(c.items()))


def to_obs(raw):
    return _model.Observation.from_dict(jax.tree.map(
        lambda x: torch.from_numpy(np.asarray(x))[None, ...], tf(dict(raw))))


def obs_of(prompt, seed):
    return ARM.obs(prompt, seed)


def infer(raw, noise, num_steps):
    with torch.no_grad():
        a = m.sample_actions("cpu", to_obs(raw),
                             noise=torch.from_numpy(noise)[None, ...].float(), num_steps=num_steps)
    return np.asarray(a, np.float32)[0, :16, :7]


CASES = ((f"① {ARM.name} 기본", ARM.prompt, 11),
         ("② 다른 프롬프트", ARM.alt_prompt, 12))
STEPS = (1, 2, 10)

print("  arm `derived`      dtype:", dtypes(m), flush=True)

# ── arm 1: derived (출하 그대로) ─────────────────────────────────────────────
out_mixed = {}
for label, prompt, seed in CASES:
    raw = obs_of(prompt, seed)
    for ns in STEPS:
        noise = np.random.RandomState(100 + ns).standard_normal((H, AD)).astype(np.float32)
        out_mixed[(label, ns)] = infer(raw, noise, ns)
        print(f"    derived      {label} {ns:>2} step 완료", flush=True)

# 음성 대조는 캐스팅 전에 같은 arm 으로 두 번
raw0 = obs_of(CASES[0][1], CASES[0][2])
noise0 = np.random.RandomState(110).standard_normal((H, AD)).astype(np.float32)
neg = float(np.abs(infer(raw0, noise0, 10) - infer(raw0, noise0, 10)).max())

# ── arm 2: derived_fp32 (제자리 캐스팅 — 같은 가중치) ────────────────────────
m = m.float()
print("  arm `derived_fp32` dtype:", dtypes(m), flush=True)

print(f"\n  {'경우':<24}{'steps':>6}{'rel':>12}{'max|Δ|':>12}")
for label, prompt, seed in CASES:
    raw = obs_of(prompt, seed)
    for ns in STEPS:
        noise = np.random.RandomState(100 + ns).standard_normal((H, AD)).astype(np.float32)
        ref = infer(raw, noise, ns)          # derived_fp32 = 기준
        got = out_mixed[(label, ns)]         # derived      = arm
        rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
        print(f"  {label:<24}{ns:>6}{rel:>12.3e}{float(np.abs(got - ref).max()):>12.3e}", flush=True)

print(f"\n  음성 대조 (derived 같은 입력 두 번)  편차 {neg:.3e}   0 이어야 한다")
