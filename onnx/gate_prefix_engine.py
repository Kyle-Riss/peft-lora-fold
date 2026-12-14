"""경계 ② 게이트 — 엔진 A 의 ONNX 가 PyTorch 와 같은 값을 내는가.

두 가지를 본다. 두 번째가 핵심이다.
  ① 트레이스에 쓴 그 입력          → 같아야 한다. 다르면 export 자체가 틀렸다
  ② **다른 프롬프트**(토큰 수가 다른)  → TracerWarning 이 경고한 것. att_masks 가 상수로
     구워졌다면 여기서 갈린다. 오류는 안 나고 값만 틀린다 — Stage 3 가 다루는 바로 그 모양이다
"""
import sys, numpy as np, torch, jax, onnxruntime as ort
import openpi.policies.policy_config as _policy_config
import openpi.models.model as _model
import _arms

ARM = _arms.get(sys.argv[1] if len(sys.argv) > 1 else "e7")
ONNX = str(ARM.onnx_dir / "prefix_a.onnx")
print(f"  arm={ARM.name}  config={ARM.config_name}", flush=True)
cfg = ARM.config()
policy = _policy_config.create_trained_policy(cfg, ARM.bundle)
m = policy._model.float().cpu().eval()                              # noqa: SLF001
dev = "cpu"

def prep(prompt, seed):
    obs = ARM.obs(prompt, seed)
    o = _model.Observation.from_dict(jax.tree.map(
        lambda x: torch.from_numpy(np.asarray(x))[None, ...], policy._input_transform(dict(obs))))  # noqa: SLF001
    with torch.no_grad():
        i, mk, lt, lm, _ = m._preprocess_observation(o, train=False)                                 # noqa: SLF001
    return [x.float() for x in i], mk, lt, lm

def kv(pkv):
    try: pairs=[(l.keys,l.values) for l in pkv.layers]
    except AttributeError: pairs=[(pkv[j][0],pkv[j][1]) for j in range(len(pkv))]
    return torch.stack([k for k,_ in pairs]), torch.stack([v for _,v in pairs])

sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
names = [i.name for i in sess.get_inputs()]

CASES = [("① 트레이스와 같은 프롬프트", ARM.prompt,      1),
         ("② 다른 프롬프트",            ARM.alt_prompt,  2),
         ("③ 또 다른 프롬프트",          ARM.alt_prompt2, 3)]
# 토큰 수를 같이 찍는다 — ②③ 가 검사하려는 것이 바로 "길이가 달라도 되는가" 다
print(f"  {'경우':<26}{'tok':>5}{'K rel':>12}{'V rel':>12}{'ppm 불일치':>12}")
for label, prompt, seed in CASES:
    imgs, mks, lt, lm = prep(prompt, seed)
    ntok = int(lm.sum())
    with torch.no_grad():
        K_t, V_t = kv(m._encode_prefix(imgs, mks, lt, lm)[0])                                        # noqa: SLF001
        ppm_t = m._encode_prefix(imgs, mks, lt, lm)[1]                                               # noqa: SLF001
    feed = {"img0": imgs[0].numpy(), "img1": imgs[1].numpy(), "img2": imgs[2].numpy(),
            "mask0": mks[0].numpy(), "mask1": mks[1].numpy(), "mask2": mks[2].numpy(),
            "lang_tokens": lt.numpy(), "lang_masks": lm.numpy()}
    assert set(feed) == set(names), f"입력 이름 불일치: 모델 {sorted(names)} vs 준 것 {sorted(feed)}"
    K_o, V_o, ppm_o = sess.run(["K","V","prefix_pad_masks"], feed)
    rel = lambda a,b: float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
    print(f"  {label:<26}{ntok:>5d}{rel(K_o,K_t.numpy()):>12.3e}{rel(V_o,V_t.numpy()):>12.3e}"
          f"{int((ppm_o!=ppm_t.numpy()).sum()):>12d}")
