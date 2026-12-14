"""추론 계약 게이트 — `OnnxPolicy` 가 PyTorch `Policy` 와 같은 값을 내는가.

엔진 게이트(§13.7)는 **텐서 수준**이었다. 이것은 **정책 수준**이다 — 변환 체인·전처리·
호스트 루프·출력 변환까지 전부 포함한 끝에서 끝까지. 서빙에 꽂을 수 있다는 유일한 증거다.

🔴 기준은 **CPU·fp32 PyTorch** 다. policy.infer 는 GPU·혼합정밀로 돌아서 그걸 기준으로 삼으면
   lowering 과 dtype 이 섞인다 (§13.10).
"""
import sys
import numpy as np
import torch

import openpi.models.model as _model
import openpi.policies.policy_config as _policy_config

import _arms
from onnx_policy import OnnxPolicy, _batched_tensors   # 같은 매퍼를 쓴다

ARM = _arms.get(sys.argv[1] if len(sys.argv) > 1 else "e6")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
H, AD = ARM.config().action_horizon if False else (ARM.config().model.action_horizon,
                                                   ARM.config().model.action_dim)

print(f"  arm={ARM.name}  bundle={ARM.bundle.name}  engines={ARM.onnx_dir}")
pol_onnx = OnnxPolicy.from_arm(ARM.name)

# 기준: 같은 번들의 CPU·fp32 PyTorch
ref = _policy_config.create_trained_policy(ARM.config(), ARM.bundle)
m = ref._model.float().cpu().eval()                                   # noqa: SLF001
tf_in, tf_out = ref._input_transform, ref._output_transform           # noqa: SLF001


def torch_infer(raw, noise):
    inp = tf_in(dict(raw))
    o = _model.Observation.from_dict(_batched_tensors(inp, torch))
    with torch.no_grad():
        a = m.sample_actions("cpu", o, noise=torch.from_numpy(noise)[None, ...].float(), num_steps=10)
    return np.asarray(tf_out({"state": np.asarray(inp["state"]),
                              "actions": np.asarray(a, np.float32)[0]})["actions"], np.float64)


print(f"\n  {'경우':<18}{'rel':>12}{'max|Δ|°':>12}")
worst = 0.0
for k in range(N):
    raw = ARM.obs(ARM.prompt if k % 2 == 0 else ARM.alt_prompt, 200 + k)
    noise = np.random.RandomState(300 + k).standard_normal((H, AD)).astype(np.float32)
    r = torch_infer(raw, noise)
    g = np.asarray(pol_onnx.infer(raw, noise=noise)["actions"], np.float64)
    assert g.shape == r.shape, f"shape 불일치 {g.shape} vs {r.shape}"
    rel = float(np.linalg.norm(g - r) / max(np.linalg.norm(r), 1e-12))
    worst = max(worst, rel)
    print(f"  입력 {k:<13}{rel:>12.3e}{float(np.abs(g - r).max()):>12.3e}")

raw = ARM.obs(ARM.prompt, 200)
noise = np.random.RandomState(300).standard_normal((H, AD)).astype(np.float32)
a = pol_onnx.infer(raw, noise=noise)["actions"]
b = pol_onnx.infer(raw, noise=noise)["actions"]
print(f"\n  음성 대조 (같은 입력 두 번)  편차 {float(np.abs(np.asarray(a) - np.asarray(b)).max()):.3e}   0 이어야 한다")
print(f"  최악 rel {worst:.3e}   (엔진 e2e 바닥 ~1e-06 과 같은 자릿수여야 한다)")
