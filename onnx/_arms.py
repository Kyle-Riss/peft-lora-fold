"""embodiment 별 로딩을 한 곳에 모은다 — 스크립트마다 config·번들 경로를 손으로 적지 않는다.

손으로 적으면 어긋나도 조용히 통과한다(이 저장소에서 세 번 났던 실패다).
여기 표가 유일한 출처이고, 스크립트는 이름만 고른다.

⚠️ E7 숫자(§13.7, 커밋 39447c1)는 이 모듈이 생기기 전에 하드코딩된 값으로 뽑혔다.
   아래 `e7` 행은 그 값과 **글자 단위로 같아야 한다.** 바꾸면 그 숫자가 무효가 된다.
"""
import dataclasses
import os
import pathlib

import numpy as np

import openpi.training.config as _config


@dataclasses.dataclass(frozen=True)
class Arm:
    name: str
    config_name: str
    bundle: pathlib.Path              # derived — export 원본
    runtime_bundle: pathlib.Path | None   # 어댑터가 그래프에 남은 미병합본 (§4.9 의 기준)
    ordinary_bundle: pathlib.Path | None  # 🔴 결함 fold. **양성 대조** — 눈금을 만든다
    dataset: pathlib.Path                 # 실제 프레임 출처 (재현도 측정)
    # ⚠️ arm 마다 **디렉터리를 가른다.** ONNX external data 는 텐서 이름으로 평평한
    #    파일이 떨어지는데 E6·E7 은 텐서 이름이 같다 — 한 디렉터리에 뽑으면 서로를
    #    조용히 덮어쓴다.
    label_image: bool          # 세 번째 슬롯에 실제 이미지가 오는가
    prompt: str                # 트레이스용 기본 프롬프트
    alt_prompt: str            # 게이트의 "다른 프롬프트" 경우. 같은 코퍼스 안에서 고른다
    alt_prompt2: str           # 세 번째 경우 — **토큰 수가 눈에 띄게 다른** 것으로 고른다
    runtime_adapter: bool = False   # True 면 어댑터를 접지 않고 그래프에 남긴다 (runtime 팔)

    @property
    def onnx_dir(self):
        d = ONNX_ROOT / self.name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def config(self):
        cfg = _config.get_config(self.config_name)
        return dataclasses.replace(cfg, model=dataclasses.replace(
            cfg.model, attn_vec_lora_runtime=self.runtime_adapter, pytorch_compile_mode=None))

    def obs(self, prompt=None, seed=None):
        """raw 관측 dict. seed=None 이면 영상 전부 0 (export 트레이스용)."""
        if seed is None:
            img = lambda: np.zeros((224, 224, 3), np.uint8)          # noqa: E731
            draw_state = lambda: np.zeros((7,), np.float32)          # noqa: E731
        else:
            r = np.random.RandomState(seed)
            img = lambda: r.randint(0, 255, (224, 224, 3)).astype(np.uint8)   # noqa: E731
            draw_state = lambda: r.standard_normal(7).astype(np.float32)      # noqa: E731

        # ⚠️ 추출 순서가 관측을 정한다. ext1 → ext2 → (label) → state.
        #    이 순서는 gate_end_to_end.py 가 E7 숫자를 뽑을 때 쓴 것과 같아야 한다.
        d = {"observation/exterior_image_1_left": img(),
             "observation/exterior_image_2_left": img()}
        if self.label_image:
            d["observation/label_image"] = img()
        d["observation/state"] = draw_state()
        d["prompt"] = prompt or self.prompt
        return d


ARMS = {
    "e7": Arm(
        name="e7",
        config_name="pi05_xarm6_grounded_lora",
        bundle=pathlib.Path(os.environ.get("PLF_WORK", ".")) / "xarm6_bundle_v1_merged",
        runtime_bundle=pathlib.Path(os.environ.get("PLF_WORK", ".")) / "xarm6_bundle_v1_fixed",
        ordinary_bundle=pathlib.Path(os.environ.get("PLF_WORK", ".")) / "xarm6_bundle_v1",
        dataset=pathlib.Path(str(pathlib.Path.home()) + "/.cache/huggingface/lerobot/local/xarm6_books_v4"),
        label_image=True,
        prompt="carry the science book to the appropriate shelf",
        alt_prompt="retract from the shelf",
        alt_prompt2="carry the liberal arts book to the appropriate shelf",
    ),
    # ⚠️ E6 는 `pi05_e6_v23_dsi` 다 — discrete_state_input 을 E7 과 맞춘 **재학습본**.
    #    옛 `pi05_magician_e6_lspeft` 번들이 아니다. 두 수치를 섞지 말 것 (로그 §13.9).
    "e6": Arm(
        name="e6",
        config_name="pi05_e6_v23_dsi",
        bundle=pathlib.Path(
            os.environ.get("OPENPI_REPO", ".") + "/checkpoints/"
            "pi05_e6_v23_dsi/e6_dsi_v1/19999_pytorch_derived"),
        runtime_bundle=pathlib.Path(
            os.environ.get("OPENPI_REPO", ".") + "/checkpoints/"
            "pi05_e6_v23_dsi/e6_dsi_v1/19999_pytorch_lora_merged"),
        # build_control_arm.py 로 체크포인트에서 다시 계산해 만든 결함 팔.
        # 변환기에 플래그를 넣지 않은 것은 의도 — 깨진 번들을 요청할 수 있는 생산 경로는
        # 깨진 번들을 출하하기 한 플래그 전이다.
        ordinary_bundle=pathlib.Path(
            os.environ.get("OPENPI_REPO", ".") + "/checkpoints/"
            "pi05_e6_v23_dsi/e6_dsi_v1/19999_pytorch_ordinary"),
        dataset=pathlib.Path(str(pathlib.Path.home()) + "/.cache/huggingface/lerobot/"
                             "Kyle-Riss/dobot_e6_pick_place_orange_v16"),
        label_image=False,                                # 세 번째 슬롯은 zeros + mask False
        # dobot_e6_pick_place_orange_v16 meta/tasks.jsonl 의 실제 문장 (task 0 / task 4)
        prompt="approach the orange box on the left side",
        alt_prompt="place the orange box in the right section",
        alt_prompt2="lift the orange box",                 # task 2 — 확연히 짧다
    ),
    # v51 = `pi05_e6_v51_dsi_valcurve` (2026-10-16, 20k). `e6`(v23_dsi) 와 같은 계열·같은
    # 시그니처(pi0.5 · dsi=True · max_token_len 200 · 3슬롯 → prefix 968)지만 **다른 모델**이다:
    # holdout split(158ep) · assets/pi05_e6_holdout_v1 로 학습했다. v23_dsi 는 198ep 전부다.
    # ⇒ 두 arm 의 숫자를 같은 표에 놓지 말 것 (로그 §13.9 와 같은 이유).
    #
    # 네 개의 10월 런 중 이것만 고른 이유: expert 가 LoRA r16 이라
    #   · `attn_vec_merge: head_summed` → export_bundle 과 젯슨 기동 게이트를 통과한다
    #   · `runtime_adapter=True` 가 실제로 rank 16 을 붙인다 (full-FT 팔에서는 조용히 None 이 된다)
    #   · `attn_vec_einsum_1/lora_a` 가 있어 build_control_arm 으로 🔴눈금을 만들 수 있다
    # v57/v58(expert full)은 위 셋이 전부 성립하지 않는다.
    #
    # 세 팔 전부 있다 (2026-10-21 에 runtime·ordinary 를 JAX 19999 에서 생성). 전부 bf16 ·
    # `--no-contract` — derived 가 그 조건으로 뽑힌 legacy 번들이라, 맞추지 않으면
    # runtime→derived 칸에서 정밀도와 fold 규칙이 **같이** 바뀌어 귀속이 깨진다.
    #   runtime   884 텐서  cb5ad890…  attn_vec_merge=runtime      (어댑터 36개가 그래프에 남음)
    #   derived   848 텐서  aefc105a…  attn_vec_merge=head_summed
    #   ordinary  848 텐서  0155ff58…  attn_vec_merge=ordinary     🔴 DEFECTIVE
    # build_control_arm 이 보고한 결함 크기: |ord-der|/|der| = 0.8963 (N=8 이면 1-1/N = 0.875)
    "e6_v51": Arm(
        name="e6_v51",
        config_name="pi05_e6_v51_dsi_valcurve",
        bundle=pathlib.Path(
            os.environ.get("OPENPI_REPO", ".") + "/checkpoints/"
            "pi05_e6_v51_dsi_valcurve/e6_dsi_valcurve_v51/19999_pytorch_bundle"),
        runtime_bundle=pathlib.Path(
            os.environ.get("OPENPI_REPO", ".") + "/checkpoints/"
            "pi05_e6_v51_dsi_valcurve/e6_dsi_valcurve_v51/19999_pytorch_runtime"),
        ordinary_bundle=pathlib.Path(
            os.environ.get("OPENPI_REPO", ".") + "/checkpoints/"
            "pi05_e6_v51_dsi_valcurve/e6_dsi_valcurve_v51/19999_pytorch_ordinary"),
        dataset=pathlib.Path(str(pathlib.Path.home()) + "/.cache/huggingface/lerobot/"
                             "Kyle-Riss/dobot_e6_pick_place_orange_v16"),
        label_image=False,                                # 세 번째 슬롯은 zeros + mask False
        # `e6` 와 **글자 단위로 같은** 문장을 쓴다 — 같은 코퍼스의 meta/tasks.jsonl task 0/4/2.
        # 프롬프트가 같아야 두 arm 의 차이가 모델 차이로만 남는다.
        prompt="approach the orange box on the left side",
        alt_prompt="place the orange box in the right section",
        alt_prompt2="lift the orange box",
    ),
}

# 🔴 결함 팔의 ONNX. "충실한 변환기가 틀린 모델을 충실하게 출하한다" 를 보이는 용도다.
#    경계 ① 을 통과 못 한 번들은 하류 변환이 아무리 정확해도 구제되지 않는다.
ARMS["e6_ordinary"] = dataclasses.replace(
    ARMS["e6"], name="e6_ordinary", bundle=ARMS["e6"].ordinary_bundle)
ARMS["xarm6_ordinary"] = dataclasses.replace(
    ARMS["e7"], name="xarm6_ordinary", bundle=ARMS["e7"].ordinary_bundle)
ARMS["e6_v51_ordinary"] = dataclasses.replace(
    ARMS["e6_v51"], name="e6_v51_ordinary", bundle=ARMS["e6_v51"].ordinary_bundle)

# runtime 팔의 ONNX. 어댑터가 그래프에 남아 있어 **연산이 더 많다** — 애초에 export 가 되는지
# 자체가 질문이다. 되면 실기의 "변환 전" 팔이 성립하고, 안 되면 실기 비교는
# ordinary vs derived 로 줄어든다 (젯슨 인계 질문의 절반).
ARMS["e6_runtime"] = dataclasses.replace(
    ARMS["e6"], name="e6_runtime", bundle=ARMS["e6"].runtime_bundle, runtime_adapter=True)
ARMS["xarm6_runtime"] = dataclasses.replace(
    ARMS["e7"], name="xarm6_runtime", bundle=ARMS["e7"].runtime_bundle, runtime_adapter=True)
ARMS["e6_v51_runtime"] = dataclasses.replace(
    ARMS["e6_v51"], name="e6_v51_runtime", bundle=ARMS["e6_v51"].runtime_bundle,
    runtime_adapter=True)

# 엔진 위치. 외장으로 옮겼을 때를 위해 환경변수로 덮어쓸 수 있다.
ONNX_ROOT = pathlib.Path(os.environ.get("ONNX_ROOT", os.path.join(os.environ.get("PLF_WORK", "."), "onnx")))


def get(name):
    """arm 을 고르고 **번들이 실제로 있는지 그 자리에서 확인한다.**

    이 표가 유일한 출처라고 적어놓고도, 번들이 외장으로 옮겨가면 표는 없는 경로를
    가리킨 채 조용히 남는다 (`e6`/`e6_ordinary`/`e6_runtime` 이 2026-10-21 현재 그렇다 —
    `e6_dsi_bundles_20261016/` 로 외장에 있다). 그 상태로 스크립트를 돌리면 적재 단계의
    먼 곳에서 다른 이유처럼 터진다. 여기서 끊는 게 싸다.
    """
    if name not in ARMS:
        raise SystemExit(f"알 수 없는 arm {name!r} — 가능한 값 {sorted(ARMS)}")
    arm = ARMS[name]
    if arm.bundle is None:
        raise SystemExit(f"arm {name!r} 에 번들 경로가 없다 (runtime/ordinary 가 아직 미생성)")
    if not arm.bundle.is_dir():
        raise SystemExit(
            f"arm {name!r} 의 번들이 없다: {arm.bundle}\n"
            "   외장으로 옮겼다면 디스크를 붙이고, 아니면 JAX 체크포인트에서 재생성할 것."
        )
    return arm
