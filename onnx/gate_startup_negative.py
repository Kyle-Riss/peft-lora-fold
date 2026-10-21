"""기동 게이트 **양성 대조** — 틀린 짝을 주면 정말 거부하는가.

통과만 모으면 게이트가 작동한다는 증거가 아니다. 여기서는 일부러 어긋난 짝을 준다:
  e6 엔진 (derived 번들에서 나옴)  +  e6_ordinary 번들
형식은 완벽하다 — 같은 config, 같은 shape, 같은 파일 이름. **값 대조로도 안 잡힌다**
(엔진 A 에 fold 결함이 없으므로). 오직 출처 번들 해시만이 가른다.
"""
import sys
import _arms
from onnx_policy import OnnxPolicy

e6, e6o = _arms.get("e6"), _arms.get("e6_ordinary")

print("  ① 맞는 짝  e6 엔진 + e6(derived) 번들")
try:
    OnnxPolicy(e6.config(), e6.bundle, e6.onnx_dir)
    print("     ✅ 통과 — 맞다")
    ok1 = True
except RuntimeError as e:
    print(f"     🔴 거부됐다 (틀림): {e}")
    ok1 = False

print("\n  ② 어긋난 짝  e6 엔진 + e6_ordinary 번들  ← 거부해야 한다")
try:
    OnnxPolicy(e6.config(), e6o.bundle, e6.onnx_dir)
    print("     🔴 통과했다 — **게이트가 작동하지 않는다**")
    ok2 = False
except RuntimeError as e:
    first = str(e).strip().splitlines()[0]
    print(f"     ✅ 거부 — {first}")
    ok2 = True

print("\n  ③ 신원 없는 엔진 디렉터리  ← 거부해야 한다")
import pathlib, tempfile
with tempfile.TemporaryDirectory() as t:
    d = pathlib.Path(t); (d / "prefix_a.onnx").write_bytes(b"x")
    try:
        OnnxPolicy(e6.config(), e6.bundle, d)
        print("     🔴 통과했다 — **게이트가 작동하지 않는다**")
        ok3 = False
    except RuntimeError as e:
        print(f"     ✅ 거부 — {str(e).strip().splitlines()[0]}")
        ok3 = True

print(f"\n  결과: {'전부 기대대로' if (ok1 and ok2 and ok3) else '🔴 실패'}")
sys.exit(0 if (ok1 and ok2 and ok3) else 1)
