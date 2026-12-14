"""derived arm 이 실제로 어떤 dtype 으로 도는지. onnx_fp32 를 놓기 전에 알아야 한다."""
import dataclasses, os, pathlib, collections, torch, json
import openpi.training.config as _config, openpi.policies.policy_config as _policy_config
cfg = _config.get_config("pi05_xarm6_grounded_lora")
cfg = dataclasses.replace(cfg, model=dataclasses.replace(
    cfg.model, attn_vec_lora_runtime=False, pytorch_compile_mode=None))
p = _policy_config.create_trained_policy(cfg, pathlib.Path(os.environ.get("PLF_WORK", ".")) / "xarm6_bundle_v1_merged")
m = p._model                                                        # noqa: SLF001
c = collections.Counter(str(t.dtype) for t in m.parameters())
n = sum(t.numel() for t in m.parameters())
print("  파라미터 dtype:", dict(c))
print(f"  파라미터 수 {n/1e9:.2f}B   bf16 기준 {n*2/1e9:.1f}GB · fp32 기준 {n*4/1e9:.1f}GB")
print(f"  A5000 가용 {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
mf = pathlib.Path(os.environ.get("PLF_WORK", ".")) / "xarm6_bundle_v1_merged/manifest.json"
if mf.exists():
    d = json.load(open(mf)); print("  manifest precision:", d.get("precision"), "| format:", d.get("bundle_format"))
