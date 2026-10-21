"""ONNX 엔진 디렉터리에 신원을 찍는다. **내용에서 유도하고, 적힌 것을 믿지 않는다.**

왜 필요한가 (로그 §13.18):
  prefix_a.onnx 그래프 proto 는 e6 · e6_ordinary · e7 · e7_ordinary 가 **바이트 단위로 같다.**
  서로 다른 로봇의 엔진 A 도 external data 632 파일 중 **36 개만** 다르다(vision LoRA).
  섞어도 이름·shape·파일수·proto 가 전부 같아 **어떤 형식 검사도 못 잡는다.**
  번들에는 weights_sha256 가 있는데 엔진에는 아무 식별자도 없었다.

⚠️ 번들 manifest 의 선언값을 읽지 않는다. 옛 번들에는 weights_sha256 가 아예 없고(E7 v1),
   있어도 그것이 내용과 맞는다는 보장이 없다 — §4.10 이 지목한 실패가 그것이다.
   여기서는 model.safetensors 를 직접 해시한다.

    uv run examples/e7/onnx/stamp_engine_manifest.py e6
    ONNX_ROOT='/media/billy/새 볼륨/e7e6_onnx_engines_20261003' \
        uv run examples/e7/onnx/stamp_engine_manifest.py e6        # 외장에 있을 때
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


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def main(arm_name):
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

    try:
        import onnxruntime
        out["onnxruntime"] = onnxruntime.__version__
    except Exception:
        pass
    out["opset"] = 17          # export 스크립트와 같아야 한다

    (d / NAME).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  ✅ {d / NAME}")
    print(f"     external_data tree_sha256 {out['external_data']['tree_sha256']}")
    print(f"     source bundle weights     {out['source_bundle_weights_sha256']}")
    for n, g in out["graphs"].items():
        print(f"     {n:16s} {g['sha256'][:16]}  {g['bytes']:,} B")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("사용법: stamp_engine_manifest.py <arm>   (ONNX_ROOT 로 위치 덮어쓰기 가능)")
    main(sys.argv[1])
