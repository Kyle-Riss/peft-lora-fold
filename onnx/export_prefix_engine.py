"""엔진 A(_encode_prefix) ONNX export 스모크.

이 단계에서 제일 많이 막힌다고 계획에 적어둔 자리다. 통과 못 하면 엔진 B 로 안 넘어간다.
  · DynamicCache 는 텐서가 아니라 export 가 안 된다 → 래퍼가 K/V 를 쌓아서 돌려준다
  · CPU·fp32 로 뽑는다. GPU 는 14.5GB 모델 + 트레이서라 25GB 에서 위험하다
"""
import sys, time, numpy as np, torch, jax
import openpi.policies.policy_config as _policy_config
import openpi.models.model as _model
import _arms

ARM = _arms.get(sys.argv[1] if len(sys.argv) > 1 else "e7")
ONNX_A = ARM.onnx_dir / "prefix_a.onnx"
print(f"  arm={ARM.name}  config={ARM.config_name}  -> {ONNX_A.name}", flush=True)

cfg = ARM.config()
policy = _policy_config.create_trained_policy(cfg, ARM.bundle)
m = policy._model                                                   # noqa: SLF001

obs = ARM.obs()                                                     # seed=None -> 전부 0
inputs = policy._input_transform(dict(obs))                         # noqa: SLF001
dev = policy._pytorch_device                                        # noqa: SLF001
o = _model.Observation.from_dict(jax.tree.map(
    lambda x: torch.from_numpy(np.asarray(x)).to(dev)[None, ...], inputs))
with torch.no_grad():
    imgs, masks, lt, lm, _ = m._preprocess_observation(o, train=False)   # noqa: SLF001

def kv_tensors(pkv):
    """DynamicCache -> (K, V) 각 [layers, b, kvheads, seq, dim]. 버전마다 접근자가 달라 둘 다 시도한다."""
    try:
        pairs = [(l.keys, l.values) for l in pkv.layers]
    except AttributeError:
        pairs = [(pkv[i][0], pkv[i][1]) for i in range(len(pkv))]
    return torch.stack([k for k, _ in pairs]), torch.stack([v for _, v in pairs])

class PrefixA(torch.nn.Module):
    """export 가능한 얼굴. 리스트·Cache 를 텐서로만 주고받는다."""
    def __init__(self, core): super().__init__(); self.core = core
    def forward(self, i0, i1, i2, m0, m1, m2, lang_tokens, lang_masks):
        pkv, ppm = self.core._encode_prefix([i0, i1, i2], [m0, m1, m2], lang_tokens, lang_masks)  # noqa: SLF001
        K, V = kv_tensors(pkv)
        return K, V, ppm

print("  CPU·fp32 로 옮기는 중 …", flush=True)
core = m.float().cpu().eval()
wrap = PrefixA(core).eval()
args = tuple(x.float().cpu() if x.is_floating_point() else x.cpu()
             for x in (imgs[0], imgs[1], imgs[2], masks[0], masks[1], masks[2], lt, lm))

with torch.no_grad():
    t0 = time.monotonic(); ref = wrap(*args)
    print(f"  PyTorch 기준 통과 {time.monotonic()-t0:.0f}s   K{tuple(ref[0].shape)} V{tuple(ref[1].shape)} ppm{tuple(ref[2].shape)}", flush=True)

t0 = time.monotonic()
torch.onnx.export(
    wrap, args, str(ONNX_A),
    input_names=["img0","img1","img2","mask0","mask1","mask2","lang_tokens","lang_masks"],
    output_names=["K","V","prefix_pad_masks"],
    opset_version=17, dynamo=False, do_constant_folding=True)
print(f"  ✅ export {time.monotonic()-t0:.0f}s", flush=True)
import subprocess; subprocess.run(["du","-sh",str(ARM.onnx_dir)])
