"""엔진 A·B 를 호스트 루프로 이어 붙여 **같은 조건의 PyTorch** 와 대조한다.

🔴 기준을 policy.infer 로 두면 안 된다. 그건 GPU·혼합정밀도(bf16 726/fp32 122)로 돌고,
   엔진은 CPU·fp32 로 뽑혔다. 그 둘을 비교하면 ONNX lowering 과 dtype 이 섞여 귀속이 안 된다.
   ⇒ 기준은 **CPU·fp32 PyTorch 의 sample_actions**. 그래야 차이가 lowering 하나뿐이다.
   (derived(혼합) ↔ derived_fp32 간격은 하네스의 별도 arm 으로 따로 잰다.)
"""
import sys, numpy as np, torch, jax, onnxruntime as ort
import openpi.policies.policy_config as _policy_config
import openpi.models.model as _model
import _arms

ARM = _arms.get(sys.argv[1] if len(sys.argv) > 1 else "e7")
ONNX = ARM.onnx_dir
print(f"  arm={ARM.name}  config={ARM.config_name}", flush=True)
cfg = ARM.config()
H, AD = cfg.model.action_horizon, cfg.model.action_dim

sA = ort.InferenceSession(str(ONNX/"prefix_a.onnx"),  providers=["CPUExecutionProvider"])
sB = ort.InferenceSession(str(ONNX/"denoise_b.onnx"), providers=["CPUExecutionProvider"])
nA = {i.name for i in sA.get_inputs()}; nB = {i.name for i in sB.get_inputs()}

policy = _policy_config.create_trained_policy(cfg, ARM.bundle)
tf = policy._input_transform                                             # noqa: SLF001
m = policy._model.float().cpu().eval()                                   # noqa: SLF001  엔진과 같은 조건

def to_obs(raw):
    return _model.Observation.from_dict(jax.tree.map(
        lambda x: torch.from_numpy(np.asarray(x))[None, ...], tf(dict(raw))))

def obs_of(prompt, seed):
    return ARM.obs(prompt, seed)

def onnx_infer(raw, noise, num_steps):
    o = to_obs(raw)
    with torch.no_grad():
        imgs, mks, lt, lm, _ = m._preprocess_observation(o, train=False)                 # noqa: SLF001
    feedA = {"img0": imgs[0].float().numpy(), "img1": imgs[1].float().numpy(), "img2": imgs[2].float().numpy(),
             "mask0": mks[0].numpy(), "mask1": mks[1].numpy(), "mask2": mks[2].numpy(),
             "lang_tokens": lt.numpy(), "lang_masks": lm.numpy()}
    assert set(feedA) == nA, f"A 입력 불일치 {sorted(nA)} vs {sorted(feedA)}"
    K, V, ppm = sA.run(["K","V","prefix_pad_masks"], feedA)
    x_t = noise[None, ...].astype(np.float32); dt = -1.0/num_steps; t = 1.0
    while t >= -dt/2:
        feedB = {"prefix_pad_masks": ppm, "K": K, "V": V, "x_t": x_t,
                 "timestep": np.array([t], np.float32)}
        assert set(feedB) == nB, f"B 입력 불일치 {sorted(nB)} vs {sorted(feedB)}"
        x_t = x_t + dt * sB.run(["v_t"], feedB)[0]
        t += dt
    return x_t[0, :16, :7]

def torch_infer(raw, noise, num_steps):
    with torch.no_grad():
        a = m.sample_actions("cpu", to_obs(raw),
                             noise=torch.from_numpy(noise)[None, ...].float(), num_steps=num_steps)
    return np.asarray(a, np.float32)[0, :16, :7]

print(f"  {'경우':<24}{'steps':>6}{'rel':>12}{'max|Δ|':>12}")
for label, prompt, seed in ((f"① {ARM.name} 기본", ARM.prompt, 11),
                            ("② 다른 프롬프트", ARM.alt_prompt, 12)):
    raw = obs_of(prompt, seed)
    for ns in (1, 2, 10):
        noise = np.random.RandomState(100+ns).standard_normal((H, AD)).astype(np.float32)
        ref = torch_infer(raw, noise, ns); got = onnx_infer(raw, noise, ns)
        print(f"  {label:<24}{ns:>6}{float(np.linalg.norm(got-ref)/max(np.linalg.norm(ref),1e-12)):>12.3e}"
              f"{float(np.abs(got-ref).max()):>12.3e}", flush=True)

raw = obs_of(ARM.prompt, 11)
noise = np.random.RandomState(110).standard_normal((H, AD)).astype(np.float32)
a, b = onnx_infer(raw, noise, 10), onnx_infer(raw, noise, 10)
print(f"\n  음성 대조 (같은 입력 두 번)  편차 {float(np.abs(a-b).max()):.3e}   0 이어야 한다")
