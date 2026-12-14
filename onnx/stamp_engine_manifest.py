"""ONNX 엔진 디렉터리에 신원을 찍는다. **내용에서 유도하고, 적힌 것을 믿지 않는다.**

왜 필요한가 (로그 §13.18):
  prefix_a.onnx 그래프 proto 는 e6 · e6_ordinary · e7 · xarm6_ordinary 가 **바이트 단위로 같다.**
  서로 다른 로봇의 엔진 A 도 external data 632 파일 중 **36 개만** 다르다(vision LoRA).
  섞어도 이름·shape·파일수·proto 가 전부 같아 **어떤 형식 검사도 못 잡는다.**
  번들에는 weights_sha256 가 있는데 엔진에는 아무 식별자도 없었다.

⚠️ 번들 manifest 의 선언값을 읽지 않는다. 옛 번들에는 weights_sha256 가 아예 없고(E7 v1),
   있어도 그것이 내용과 맞는다는 보장이 없다 — §4.10 이 지목한 실패가 그것이다.
   여기서는 model.safetensors 를 직접 해시한다.

    uv run onnx/stamp_engine_manifest.py e6
    ONNX_ROOT=<engine directory> \
        uv run onnx/stamp_engine_manifest.py e6        # 외장에 있을 때
"""
import datetime
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import _arms

NAME = "engine_manifest.json"


def sha256_file(p, h=None):
    h = h or hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h


def sha256_tree(paths):
    """파일 집합의 순서 독립 해시 — 경로와 내용을 모두 섞는다."""
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: x.name):
        h.update(p.name.encode())
        h.update(sha256_file(p).digest())
    return h.hexdigest()


# 엔진을 재현하는 데 필요한 경로. 이 중 하나라도 HEAD 와 다르면 git_commit 은 거짓이 된다.
# ⚠️ 새 모듈이 export 경로에 들어오면 여기에 추가할 것. 빠뜨리면 조용히 통과한다.
EXPORT_PATHS = (                       # in this repository
    "onnx/",
    "convert/convert_jax_to_pytorch_lora_merged.py",
)
OPENPI_EXPORT_PATHS = (                # in the training repository
    "src/openpi/models/",
    "src/openpi/models_pytorch/",
    "src/openpi/policies/",
    "src/openpi/training/config.py",
    "src/openpi/transforms.py",
)

# The export runs code from two repositories, so both states are recorded:
#   this repository (onnx/, convert/) and the training repository whose src/ provides
#   openpi -- found from the openpi actually imported, not from a path someone typed.
REPO = pathlib.Path(__file__).resolve().parents[1]


def _openpi_repo():
    try:
        import openpi
        return pathlib.Path(openpi.__file__).resolve().parents[2]
    except Exception:
        return None


def _git(*args, repo=REPO):
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, text=True, check=True).stdout


def git_commit(repo=REPO):
    try:
        return _git("rev-parse", "--short", "HEAD", repo=repo).strip()
    except Exception:
        return None


def git_state(allow_dirty=False, repo=REPO, export_paths=EXPORT_PATHS):
    """HEAD 와 작업트리의 관계를 기록한다 — **export 경로가 더러우면 거부한다.**

    v51 엔진의 1차 manifest 는 `git_commit: 39447c1` 을 적었는데 그 커밋에는 하네스도
    CumSum 수정도 없었다. 검사가 없어서 경고조차 나지 않았다. 커밋 해시는 계약값이고,
    재현에 쓸 수 없는 계약값은 없는 것보다 나쁘다 — 젯슨이 그것을 믿고 체크아웃한다.

    docs 나 분석 스크립트가 더러운 것은 엔진과 무관하므로 세어서 적기만 한다.
    """
    try:
        rows = [ln for ln in _git("status", "--porcelain", repo=repo).splitlines() if ln.strip()]
    except Exception:
        return {"git_state": "확인 못 함 — git 이 없거나 저장소가 아니다"}

    # 추적 중인데 HEAD 와 다른 것만 본다. 미추적(??)은 import 되지 않으므로 제외.
    tracked = [ln[3:].strip() for ln in rows if not ln.startswith("??")]
    hot = sorted(p for p in tracked if any(p.startswith(x) for x in export_paths))
    cold = len(tracked) - len(hot)

    if hot and not allow_dirty:
        raise SystemExit(
            f"🔴 export 경로가 HEAD 와 다르다 ({repo}) — 스탬프를 거부한다.\n"
            + "".join(f"     {p}\n" for p in hot)
            + "   이 상태로 찍으면 manifest 의 git_commit 으로는 엔진을 재현할 수 없다.\n"
            "   커밋하고 다시 export 하거나, 재현을 포기하는 뜻으로 --allow-dirty 를 붙여라."
        )

    return {"git_dirty_export_paths": hot or None,
            "git_dirty_other_count": cold,
            "git_dirty_waived": bool(hot) or None}


def main(arm_name, allow_dirty=False):
    state = git_state(allow_dirty)          # 해시를 재기 전에 거부한다 — 13 GB 를 헛돌리지 않게
    op_repo = _openpi_repo()
    op_state = (git_state(allow_dirty, repo=op_repo, export_paths=OPENPI_EXPORT_PATHS)
                if op_repo else {"git_state": "openpi 를 import 하지 못했다"})
    arm = _arms.get(arm_name)
    d = arm.onnx_dir
    if not d.is_dir():
        raise SystemExit(f"엔진 디렉터리가 없다: {d}")

    graphs = sorted(d.glob("*.onnx"))
    if not graphs:
        raise SystemExit(f"{d} 에 .onnx 가 없다")
    ext = [p for p in d.iterdir() if p.is_file() and p.suffix != ".onnx" and p.name != NAME]

    print(f"  arm={arm.name}  dir={d}", flush=True)
    print(f"  그래프 {len(graphs)} · external data {len(ext)} 파일 — 해시 계산 중 …", flush=True)

    out = {
        "arm": arm.name,
        "config_name": arm.config_name,
        "runtime_adapter": arm.runtime_adapter,
        "source_bundle": str(arm.bundle),
        "stamped_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        **{k: v for k, v in state.items() if v is not None},
        "openpi_repo": op_repo.name if op_repo else None,
        "openpi_git_commit": git_commit(op_repo) if op_repo else None,
        **{f"openpi_{k}": v for k, v in op_state.items() if v is not None},
        "graphs": {p.name: {"sha256": sha256_file(p).hexdigest(), "bytes": p.stat().st_size}
                   for p in graphs},
        "external_data": {
            "file_count": len(ext),
            "bytes": sum(p.stat().st_size for p in ext),
            # ⚠️ 그래프 proto 는 arm 을 가르지 못한다. 가르는 것은 이 값이다.
            "tree_sha256": sha256_tree(ext) if ext else None,
        },
    }

    # 출처 번들 — manifest 의 선언값이 아니라 safetensors 내용에서 유도한다
    w = arm.bundle / "model.safetensors"
    if w.is_file():
        out["source_bundle_weights_sha256"] = sha256_file(w).hexdigest()
        out["source_bundle_weights_bytes"] = w.stat().st_size
    else:
        out["source_bundle_weights_sha256"] = None
        out["source_bundle_note"] = f"{w} 없음 — 번들이 로컬에 없으면 나중에 채울 것"

    # 변환에 참여한 도구 전부. opset 만으로는 그래프를 설명하지 못한다 — 같은 opset 에서도
    # exporter 판본에 따라 노드 구성이 갈린다(젯슨의 Cos(double) 이 그 예다).
    for mod in ("onnx", "onnxruntime", "torch"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    out["opset"] = 17          # export 스크립트와 같아야 한다

    (d / NAME).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  ✅ {d / NAME}")
    print(f"     git {out['git_commit']}"
          + (f"  ⚠️ export 경로 {len(state['git_dirty_export_paths'])}개 더러움(묵인됨)"
             if state.get("git_dirty_export_paths") else "  (export 경로 깨끗)")
          + f"  · 그 밖 수정 {state.get('git_dirty_other_count', '?')}개")
    print(f"     external_data tree_sha256 {out['external_data']['tree_sha256']}")
    print(f"     source bundle weights     {out['source_bundle_weights_sha256']}")
    for n, g in out["graphs"].items():
        print(f"     {n:16s} {g['sha256'][:16]}  {g['bytes']:,} B")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        raise SystemExit("사용법: stamp_engine_manifest.py <arm> [--allow-dirty]"
                         "   (ONNX_ROOT 로 위치 덮어쓰기 가능)")
    main(args[0], allow_dirty="--allow-dirty" in sys.argv[1:])
