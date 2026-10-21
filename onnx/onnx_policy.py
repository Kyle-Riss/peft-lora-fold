"""ONNX/TensorRT 서빙 정책 — 기존 `Policy` 와 같은 자리에 꽂힌다.

게이트 스크립트가 호스트 루프를 들고 있었을 뿐 서빙에 꽂을 수 있는 것이 없었다. 이것이
그 자리를 메운다. 추론 계약은 다음 셋이다:

  ① 변환 체인   `policy_config.build_transform_lists` 를 **그대로** 부른다. 베끼지 않는다.
                 베끼면 어긋나도 형식은 통과하고 값만 틀린다.
  ② 전처리      `preprocess_observation_pytorch` — 모듈 함수라 **가중치가 필요 없다.**
                 7 GB 모델을 올리지 않고 돈다.
  ③ 호스트 루프  Euler 적분은 그래프 밖에 둔다. `num_steps` 가 호출 인자로 남는다.

🔴 **기동 게이트 (경계 ④).** 적재 시 엔진의 `engine_manifest.json` 이 선언한
`source_bundle_weights_sha256` 와 실제 번들 `model.safetensors` 의 해시를 대조하고,
다르면 **서빙을 거부한다.** 이것이 필요한 이유는 로그 §13.18 에 있다 —

    prefix_a.onnx 그래프 proto 는 e6 · e6_ordinary · e7 · e7_ordinary 가 바이트 단위로 같고,
    서로 다른 로봇의 엔진 A 도 external data 632 파일 중 36 개만 다르다.
    섞어도 이름·shape·파일수·proto 가 전부 같아 어떤 형식 검사도 못 잡는다.

⚠️ 엔진 A 만으로는 derived 와 ordinary 를 **가를 수 없다**(결함이 거기 없다). 그래서 게이트는
   엔진 파일이 아니라 **출처 번들의 가중치 해시**를 본다.

사용:
    policy = OnnxPolicy.from_arm("e6")                       # _arms.py 의 표를 쓴다
    policy = OnnxPolicy(train_config, bundle_dir, onnx_dir)  # 직접 지정
    out = policy.infer(obs)        # {"actions": (16,7), "state": ..., "policy_timing": {...}}
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time
from typing import Any

import numpy as np
from openpi_client import base_policy as _base_policy

import openpi.models.model as _model
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing
import openpi.policies.policy_config as _policy_config
import openpi.transforms as transforms
from openpi.training import checkpoints as _checkpoints

MANIFEST = "engine_manifest.json"


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()




def _ort_session_factory(providers):
    """기본 실행기 — onnxruntime. providers 로 TensorrtExecutionProvider 를 넣을 수 있다."""
    import onnxruntime as ort
    provs = providers or ["CPUExecutionProvider"]

    def make(path):
        return ort.InferenceSession(str(path), providers=provs)
    return make


def _describe(session) -> str:
    """실행기 신원. 측정 산출물에 반드시 동봉한다 (조용한 fallback 탐지)."""
    try:
        return ",".join(session.get_providers())
    except AttributeError:
        return getattr(session, "describe", lambda: type(session).__name__)()


def _batched_tensors(tree, torch):
    """중첩 dict 를 보존하며 모든 잎을 (1, ...) 배치 텐서로. 

    ⚠️ 변환 출력은 평평하지 않다 — `image` · `image_mask` 가 슬롯별 dict 다.
       평평하게 돌리면 dict 가 numpy object 배열이 되어 터진다.
    ⚠️ 배포 경로라 jax.tree.map 을 쓰지 않는다 (젯슨에 jax 를 요구하지 않기 위해).
    """
    if isinstance(tree, dict):
        return {k: _batched_tensors(v, torch) for k, v in tree.items()}
    return torch.from_numpy(np.asarray(tree))[None, ...]


class OnnxPolicy(_base_policy.BasePolicy):
    def __init__(
        self,
        train_config,
        bundle_dir: pathlib.Path | str,
        onnx_dir: pathlib.Path | str,
        *,
        num_steps: int = 10,
        providers: list | None = None,
        trust_manifest: bool = False,
        session_factory=None,
    ):
        import torch

        self._torch = torch
        self.bundle = pathlib.Path(bundle_dir)
        self.onnx_dir = pathlib.Path(onnx_dir)
        self.num_steps = num_steps

        self._startup_gate(trust_manifest)

        # ── 변환 체인: 유일한 출처를 부른다 (베끼지 않는다) ───────────────────
        data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
        if data_config.asset_id is None:
            raise ValueError("asset_id 가 없으면 norm_stats 를 못 읽는다")
        norm_stats = _checkpoints.load_norm_stats(self.bundle / "assets", data_config.asset_id)
        ins, outs = _policy_config.build_transform_lists(data_config, norm_stats)
        self._input_transform = transforms.compose(ins)
        self._output_transform = transforms.compose(outs)

        self._image_keys = tuple(getattr(train_config.model, "image_keys", _preprocessing.IMAGE_KEYS))
        self.action_horizon = train_config.model.action_horizon
        self.action_dim = train_config.model.action_dim
        self._metadata = dict(getattr(train_config, "policy_metadata", None) or {})

        # ── 실행기 — 유일하게 갈아끼우는 자리 ────────────────────────────────
        # 🔴 TRT 로 갈 때 **이 줄 말고는 아무것도 바꾸지 않는다.** 변환 체인·전처리·
        #    호스트 루프·기동 게이트가 전부 유지된다. 전처리를 다시 짜는 순간
        #    「배포는 기존 도구로 뽑는다」가 경고한 자리가 새로 생긴다.
        #    session_factory(onnx_path) -> run(names, feed)->list[ndarray] · get_inputs()->[.name]
        self._factory = session_factory or _ort_session_factory(providers)
        self._sA = self._factory(self.onnx_dir / "prefix_a.onnx")
        self._sB = self._factory(self.onnx_dir / "denoise_b.onnx")
        self._nA = {i.name for i in self._sA.get_inputs()}
        self._nB = {i.name for i in self._sB.get_inputs()}

        # 🔴 어느 실행기가 실제로 돌았는지 찍는다. ORT TRT provider 는 노드를 못 받으면
        #    **조용히** CUDA/CPU 로 떨어진다 — "trt 로 쟀다" 가 거짓이 될 수 있다.
        self.runtime_report = {
            "prefix_a": _describe(self._sA),
            "denoise_b": _describe(self._sB),
        }
        print(f"  [executor] A={self.runtime_report['prefix_a']}  "
              f"B={self.runtime_report['denoise_b']}", flush=True)

    # ── 기동 게이트 ──────────────────────────────────────────────────────────
    def _startup_gate(self, trust_manifest: bool) -> None:
        mf = self.onnx_dir / MANIFEST
        if not mf.is_file():
            raise RuntimeError(
                f"{mf} 가 없다. 신원 없는 엔진은 서빙하지 않는다 — 디렉터리 이름은 증거가 아니다.\n"
                f"  고치려면: uv run examples/e7/onnx/stamp_engine_manifest.py <arm>"
            )
        m = json.loads(mf.read_text(encoding="utf-8"))
        declared = m.get("source_bundle_weights_sha256")
        if declared is None:
            raise RuntimeError(f"{mf} 에 source_bundle_weights_sha256 이 없다. 다시 찍을 것.")

        w = self.bundle / "model.safetensors"
        if not w.is_file():
            raise RuntimeError(f"{w} 가 없다 — 엔진이 어느 번들에서 나왔는지 확인할 수 없다.")

        if trust_manifest:
            # ⚠️ 해시를 건너뛴다. 왜 켰는지가 로그에 남아야 한다.
            print(f"  [startup gate] WAIVED --trust-manifest: {w} 를 해시하지 않았다. "
                  f"선언값 {declared[:16]} 를 그대로 믿는다.", flush=True)
            self.manifest = m
            return

        t0 = time.monotonic()
        actual = _sha256(w)
        if actual != declared:
            raise RuntimeError(
                "🔴 기동 게이트 실패 — 엔진이 이 번들에서 나오지 않았다. 서빙 거부.\n"
                f"  엔진   {self.onnx_dir}\n"
                f"    선언  {declared}\n"
                f"  번들   {w}\n"
                f"    실제  {actual}\n"
                "  ⚠️ 엔진 A 는 fold 결함을 담지 않으므로, 값 대조로는 이 불일치가 안 잡힌다 (§13.18)."
            )
        print(f"  [startup gate] ok  arm={m.get('arm')}  weights={actual[:16]}  "
              f"({time.monotonic() - t0:.1f}s)", flush=True)
        self.manifest = m

    # ── 추론 ─────────────────────────────────────────────────────────────────
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        torch = self._torch
        t0 = time.monotonic()

        inputs = self._input_transform(dict(obs))
        observation = _model.Observation.from_dict(_batched_tensors(inputs, torch))
        with torch.no_grad():
            pre = _preprocessing.preprocess_observation_pytorch(
                observation, train=False, image_keys=self._image_keys
            )
        imgs = list(pre.images.values())
        masks = list(pre.image_masks.values())

        feed_a = {"lang_tokens": pre.tokenized_prompt.numpy(),
                  "lang_masks": pre.tokenized_prompt_mask.numpy()}
        for i, (im, mk) in enumerate(zip(imgs, masks, strict=True)):
            feed_a[f"img{i}"] = im.float().numpy()
            feed_a[f"mask{i}"] = mk.numpy()
        # 🔴 이름으로 넣고 집합을 대조한다. 위치로 넣으면 엉뚱한 배열이 들어가도 조용히 통과한다.
        if set(feed_a) != self._nA:
            raise RuntimeError(f"엔진 A 입력 불일치: 모델 {sorted(self._nA)} vs 준 것 {sorted(feed_a)}")
        K, V, ppm = self._sA.run(["K", "V", "prefix_pad_masks"], feed_a)

        if noise is None:
            noise = np.random.standard_normal((self.action_horizon, self.action_dim)).astype(np.float32)
        x_t = np.asarray(noise, np.float32)
        if x_t.ndim == 2:
            x_t = x_t[None, ...]

        dt = -1.0 / self.num_steps
        t = 1.0
        while t >= -dt / 2:
            feed_b = {"prefix_pad_masks": ppm, "K": K, "V": V, "x_t": x_t,
                      "timestep": np.array([t], np.float32)}
            if set(feed_b) != self._nB:
                raise RuntimeError(f"엔진 B 입력 불일치: 모델 {sorted(self._nB)} vs 준 것 {sorted(feed_b)}")
            x_t = x_t + dt * self._sB.run(["v_t"], feed_b)[0]
            t += dt

        out = self._output_transform({"state": np.asarray(inputs["state"]), "actions": x_t[0]})
        out["policy_timing"] = {"infer_ms": (time.monotonic() - t0) * 1000}
        return out

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    # ── 편의 ─────────────────────────────────────────────────────────────────
    @classmethod
    def from_arm(cls, arm_name: str, **kw) -> OnnxPolicy:
        import _arms
        arm = _arms.get(arm_name)
        return cls(arm.config(), arm.bundle, arm.onnx_dir, **kw)
