"""엔진 B(denoise_step) export + 게이트. 한 스텝만 담고 루프는 호스트에 남는다."""
import sys, time, numpy as np, torch, jax, onnxruntime as ort
import openpi.policies.policy_config as _policy_config
import openpi.models.model as _model
import _arms

ARM = _arms.get(sys.argv[1] if len(sys.argv) > 1 else "e7")
ONNX_B = ARM.onnx_dir / "denoise_b.onnx"
print(f"  arm={ARM.name}  config={ARM.config_name}  -> {ONNX_B.name}", flush=True)

cfg = ARM.config()
policy = _policy_config.create_trained_policy(cfg, ARM.bundle)
m = policy._model.float().cpu().eval()                                   # noqa: SLF001

def prep(prompt, seed):
    obs = ARM.obs(prompt, seed)
    o = _model.Observation.from_dict(jax.tree.map(
        lambda x: torch.from_numpy(np.asarray(x))[None, ...], policy._input_transform(dict(obs))))  # noqa: SLF001
    with torch.no_grad():
        i, mk, lt, lm, st = m._preprocess_observation(o, train=False)                               # noqa: SLF001
    return [x.float() for x in i], mk, lt, lm, st.float()

class Cache(list):
    """DynamicCache 를 흉내내되 텐서만 담는다. denoise_step 이 인덱싱만 하면 이걸로 충분하다."""

def to_cache(K, V):
    from transformers.cache_utils import DynamicCache
    c = DynamicCache()
    for i in range(K.shape[0]):
        c.update(K[i], V[i], i)
    return c

class DenoiseB(torch.nn.Module):
    def __init__(self, core): super().__init__(); self.core = core
    def forward(self, state, prefix_pad_masks, K, V, x_t, timestep):
        return self.core.denoise_step(state, prefix_pad_masks, to_cache(K, V), x_t, timestep)

imgs, mks, lt, lm, st = prep(ARM.prompt, 1)
with torch.no_grad():
    pkv, ppm = m._encode_prefix(imgs, mks, lt, lm)                                                   # noqa: SLF001
    try: pairs=[(l.keys,l.values) for l in pkv.layers]
    except AttributeError: pairs=[(pkv[j][0],pkv[j][1]) for j in range(len(pkv))]
    K = torch.stack([k for k,_ in pairs]).float(); V = torch.stack([v for _,v in pairs]).float()
H, AD = cfg.model.action_horizon, cfg.model.action_dim
x_t = torch.from_numpy(np.random.RandomState(7).standard_normal((1,H,AD)).astype(np.float32))
ts  = torch.tensor([1.0], dtype=torch.float32)

wrap = DenoiseB(m).eval()
args = (st, ppm, K, V, x_t, ts)
with torch.no_grad():
    t0=time.monotonic(); ref = wrap(*args)
print(f"  PyTorch 기준 통과 {time.monotonic()-t0:.0f}s  v_t {tuple(ref.shape)} {ref.dtype}", flush=True)

t0=time.monotonic()
torch.onnx.export(wrap, args, str(ONNX_B),
    input_names=["state","prefix_pad_masks","K","V","x_t","timestep"], output_names=["v_t"],
    opset_version=17, dynamo=False, do_constant_folding=True)
print(f"  ✅ export {time.monotonic()-t0:.0f}s", flush=True)

sess = ort.InferenceSession(str(ONNX_B), providers=["CPUExecutionProvider"])
names=[i.name for i in sess.get_inputs()]
print(f"\n  {'경우':<26}{'v_t rel':>12}")
for label, prompt, seed, tval in (("① 같은 입력", ARM.prompt,1,1.0),
                                  ("② 다른 프롬프트",  ARM.alt_prompt,2,1.0),
                                  ("③ 다른 timestep",  ARM.prompt,1,0.5)):
    i2,mk2,lt2,lm2,st2 = prep(prompt, seed)
    with torch.no_grad():
        p2,ppm2 = m._encode_prefix(i2,mk2,lt2,lm2)                                                   # noqa: SLF001
        try: pr=[(l.keys,l.values) for l in p2.layers]
        except AttributeError: pr=[(p2[j][0],p2[j][1]) for j in range(len(p2))]
        K2=torch.stack([k for k,_ in pr]).float(); V2=torch.stack([v for _,v in pr]).float()
        t2=torch.tensor([tval],dtype=torch.float32)
        ref2 = wrap(st2, ppm2, K2, V2, x_t, t2)
    feed = {"prefix_pad_masks": ppm2.numpy(), "K": K2.numpy(),
            "V": V2.numpy(), "x_t": x_t.numpy(), "timestep": t2.numpy()}
    assert set(feed) == set(names), f"입력 이름 불일치: 모델 {sorted(names)} vs 준 것 {sorted(feed)}"
    got = sess.run(["v_t"], feed)[0]
    print(f"  {label:<26}{float(np.linalg.norm(got-ref2.numpy())/max(np.linalg.norm(ref2.numpy()),1e-12)):>12.3e}")

# 엔진 디렉터리가 완성됐으니 신원을 찍는다 — 그래프 proto 는 arm 을 가르지 못한다 (§13.18)
import stamp_engine_manifest  # noqa: E402
print()
stamp_engine_manifest.main(ARM.name)
