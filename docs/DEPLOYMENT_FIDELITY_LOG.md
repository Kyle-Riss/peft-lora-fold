# JAX→PyTorch VLA 배포 충실도 — 통합 기록

2026-08-13 ~ 08-16

측정 환경 두 대를 분리해서 적는다.

```
RTX A5000 (24564 MiB, driver 550.163.01)   변환 · 수치 정확성 · 학습
Jetson AGX Orin + xArm6                     실제 배포 · 로봇 거동
```

각 수치 옆에 출처를 표시한다. `[R]` 학습서버 실측, `[J]` 젯슨 측 보고,
`[P]` 이전 세션 산출(재확정 필요).

수식과 증명은 `docs/LORA_FOLD_PROPOSITION.md`. 여기서는 반복하지 않는다.

---

## 0. 한 문장

> 공개 einsum-LoRA 구현들은 **아무도 적어두지 않은 불변식**에 기대고 있다 —
> up-projection에 수축 label이 남지 않는다는 것. 성립하면 통상적인 행렬식 folding이
> 맞고, 깨지면 학습된 operator semantics를 보존하지 못하며, 그 실패는 키·shape·dtype이
> 전부 동일해 **조용하다.** 이 불변식을 einsum index 구조에서 판정 가능한 조건으로
> 정식화하고, 위반 시 번들 생성을 중단하는 fail-closed 게이트를 제시하며, 계약 위반이
> 연산자 오차에서 **실제 로봇 거동**까지 전파되는 과정을 정량화한다.
>
> 조사한 공개 JAX einsum-LoRA 구현 중 weight fold를 **참조 구현으로 제공하는 것은 없다**
> (§4.8). 시도하지 않은 쪽은 회피했고, 시도한 유일한 구현은 무너졌다.

---

# C1 — 문제: 조용한 실패

## 1.1 무엇이 조용한가

잘못 접은 번들과 올바른 번들은 **텐서 848개, 키 집합, shape, dtype이 전부 같다.**
따라서 다음이 전부 통과한다. `[R]`

```
가중치 대조            양쪽이 같은 형태의 병합 weight 를 갖는다
strict 로딩            빠진 키 없음 (missing 은 tied lm_head 2개뿐)
어댑터 배선 확인        36개 텐서 정상 소비, 전부 비-0
추론 smoke test        에러 없이 돌고 그럴듯한 값이 나온다
학습 손실              0.0155 수렴
손으로 만든 참조 구현    같은 folding 가정을 물려받아 통과
```

**틀린 것은 값뿐이다.** 그리고 증상이 *진폭이 작은 정책* 으로 나타나
**"학습이 덜 됐다 / 데이터가 부족하다"와 관측상 구분되지 않는다** — 처방이 정반대인데도.

## 1.2 학습 환경에서는 관측되지 않는다

이 결함은 **배포 대상 기기에서만 드러났다.** 학습 쪽에는 신호가 없다. 증상이 나타난 곳은
실제 로봇의 궤적뿐이었고, 거기서 팔은 시연 관절 봉투 밖으로 나가 j6를 **+182.8°** 까지
감았다 (시연 최대 +107.6°). `[J]`

문제를 "변환"으로 좁히는 데는 다른 후보를 전부 배제하는 감별 진단이 필요했다 — 13개
가설을 전부 측정했다: 가중치 bitwise, strict 로딩, RMSNorm 기본값, 실행 정밀도, 통합
루프, 모델 증폭, E6 대조, 서빙 캐시 경로, 입력(prefix/suffix/adaRMS), 피연산자 정밀도,
RoPE, teacher-forced block 0, 그리고 **어댑터 fold 규칙**. `[R]`

> ⭐ **논문 함의**: 이 결함군은 **학습 환경의 검사로는 잡히지 않고 배포 대상 환경의
> 거동으로만 드러난다.** 그것이 conversion-time 게이트가 필요한 이유다 — 증상이 나타나는
> 곳과 원인을 고칠 수 있는 곳이 다른 기계다.

## 1.3 결함의 위치

액션 전문가(`gemma_300m_lora_r16`, width 1024, heads 8, head_dim 256, rank 16)의
**출력 투영** `attn_vec_einsum_1`. `src/openpi/models/gemma.py:260`.

openpi는 LoRA 식을 손으로 쓰지 않는다. `lora.Einsum`이 base einsum 문자열을 치환해
두 LoRA einsum을 자동 생성한다 (`lora.py:_make_lora_eqns`). **문자열 치환일 뿐이라 결과
식의 성립을 검사하지 않는다.**

```
q_einsum    BTD,NDH->BTNH   →  eqn_b  BTNL,NLH->BTNH    N 이 양쪽에 있음  → 배치축
attn_vec    BTNH,NHD->BTD   →  eqn_b  BTL,NLD->BTD      N 이 우변에만    → 순수 합산
```

`attn_vec`의 `eqn_b`에서 `N`은 좌변(`BTL`)에도 출력(`BTD`)에도 없다. einsum은 그런 라벨을
**합산해버린다.** 8개 head의 `B`가 하나로 합쳐져 모든 head가 같은 rank 벡터를 읽는다 —
**head가 결합돼 있다.**

`axes=(-2,-1)`은 4개 어댑터가 공유하는 기본값이다. `q/kv`에서는 `(D,H)` = (입력축, 출력축)을
집어 `N`이 배치로 남는다. `attn_vec`은 weight shape가 `(N,H,D)`라 같은 `axes`가 `(H,D)`를
집고, **base einsum이 수축하는 축인 `N`이 고아가 된다.**

```
기존   dW[n,h,d] = Σ_l a[n,h,l] · b[n,l,d]
정상   dW[n,h,d] = Σ_l a[n,h,l] · ( Σ_n' b[n',l,d] )
```

## 1.4 뿌리 숫자 — 27%

```
어댑터가 출력을 움직이는 양     0.05922
잘못된 fold 가 재현한 양        0.01600   =  27%      →  73% 를 버렸다
```
`[R]`

**우연한 수가 아니다.** head 8개의 `b`를 합쳐야 하는데 하나만 쓰면 노름이 `1/√8 ≈ 35%`로
줄고, 부호 상쇄를 감안하면 27%에 떨어진다.

E7 체크포인트 실측: `[R]`

```
derived vs 기존 A@B     rel 0.9108
기존 규칙이 보존한 노름    28.2%
|dW|/|W|                정상 0.0688   vs   기존 0.0162
```

누락된 73%가 **18개 블록 전체**의 attention 출력을 오염시키고, flow matching의 10 Euler
step이 매번 이미 틀린 상태에서 출발하면서 증폭된다.

---

# C2 — 이론: 식에서 규칙을 유도한다

## 2.0 존재 vs 구성 — 이 논문이 서는 자리

LoRA 문헌은 "언제 접을 수 있는가"에 **이미 답했다.** 추론 시점에 선형이면 접힌다. 학습
중에만 비선형인 방법은 추론에서 affine으로 환원되어 mergeable하고, 추론에서도 비선형을
유지하는 방법은 non-mergeable이다 (§D1.1).

그 답은 **존재**의 답이다. **구성**의 답이 아니다.

```
존재    선형이면 등가 weight 가 존재한다            ← 문헌이 답한 것
구성    그 weight 를 어떻게 만드는가                ← 생태계가 쓰는 답은 하나뿐: W + A@B
                                                     그건 수축 축이 하나일 때만 옳다
```

**openpi의 출력 투영 어댑터는 `x`에 대해 완전히 선형이다.** 문헌의 조건을 통과한다. 등가
weight는 실제로 존재한다 — §2.1이 그걸 준다. 그런데 `W + A@B`는 **그 weight가 아니다**
(§4.8 X1, rel 6.2e-01).

**Proposition 1은 존재 정리가 아니라 구성 규칙이다.** 문헌이 존재를 보장한 자리에서,
그 대상을 실제로 적어준다.

## 2.1 규칙

```
O   = L(b_rhs) \ ( L(a_out) ∪ L(out) )                     orphan axes
dW  = einsum( a_rhs , b_rhs∖O -> rhs ;  A , Σ_O B )
```

`O = ∅`이면 이 식이 **정확히 `W + A@B`로 환원된다.** 하나의 식이 두 경우를 모두 덮는다.

## 2.2 Proposition 1

가정은 셋이고, 그중 **추가 구조 조건은 A3 하나뿐**이다.

| | |
|---|---|
| A1 | 평범한 Einstein summation (피연산자당 라벨 1회, ellipsis·diagonal 없음) |
| A2 | rank 라벨 `L`이 base 식에 없음 (`make_lora_eqns`가 강제) |
| **A3** | **`β ∈ L(out)`** — rank 축이 첫 수축에서 살아남는 조건 |

A3를 위반하면 `eqn_a`가 rank를 즉시 합산해 **접을 병목 자체가 없다.**

**필요 없는 것도 명시한다**: `α`가 수축될 필요는 없다. `BTD,NDH->BTNH` with `axes=(0,2)`는
`α = N`이 출력에도 있는데 정확히 접힌다 (9.5e-08). *"두 라벨은 수축축 하나 + 출력축 하나"*
라는 자연스러운 추측은 **증명이 요구하는 것보다 강하다.** `[R]`

⚠️ A3 위반 시 구현이 raise하는 것은 **정리의 결과가 아니라 fail-closed 동작**이다.
수학은 "인수분해가 존재하지 않는다"까지만 말한다.

## 2.3 어댑터별 병합 등가성 `[R]`

| 어댑터 | 런타임 대비 상대오차 |
|---|---|
| `q_einsum_1` | 1.35e-15 ✅ |
| `kv_einsum_1` | 1.35e-15 ✅ |
| `mlp_1/gating_einsum` | 1.33e-15 ✅ |
| `mlp_1/linear` | 2.71e-15 ✅ |
| **`attn_vec_einsum_1`** | **5.77e-02** 🔴 |

**5곳 중 정확히 하나만 실패한다 — 변환기는 80% 맞았고 틀린 20%가 안 보였다.**

---

# C3 — 시스템: 이름 없는 lowering + fail-closed 게이트

## 3.1 변환기에 연산자 이름이 없다

병합 루프가 어댑터 6개를 **동일하게** 처리하고 규칙은 식에서 나온다. `attn_vec`라는
**문자열이 코드에 없다.** "특수 케이스 등록" 단계가 필요 없었다.

## 3.2 게이트

올바른 번들과 결함 번들은 **키가 같아 strict 로딩이 막지 못한다.** 검사는 **두 형태가
아직 같이 있는 변환 시점에만** 가능하다.

`assert_merge_parity`가 병합 **전에** 실행돼, 어댑터마다 layer마다 같은 랜덤 활성을 런타임
형태와 병합 weight에 통과시키고 `1e-5`를 넘으면 변환을 중단한다. `[R]`

```
기존 규칙으로 attn_vec    rel 0.9108      (허용치의 9만배)
현재 규칙                 최대 1.5e-06
```

어댑터가 하나도 없는 체크포인트도 거부한다 — 그게 upstream #958이 보고한 실패다.

**실효성 실증** — 결함 번들을 의도적으로 재생성하는 데 필요했던 것: `[R]`

```
① fold_delta 를 np.matmul 로 교체        1줄
② assert_merge_parity 우회               1줄   ← 이게 없으면 변환이 중단된다
```

**①만으로는 번들이 안 나온다.**

**게이트 실효성 — 결함 변종별** `[R]` (2026-08-16 갱신)

| 결함 변종 | 어디서 잡히나 | 우회에 필요한 것 |
|---|---|---|
| `fold_delta` → `np.matmul` (ordinary fold) | `assert_merge_parity` (rel 0.9108) | 게이트 우회 1줄 |
| 어댑터가 통째로 빠진 체크포인트 | `assert_merge_parity` (어댑터 부재 거부) | 게이트 우회 |
| 병합 후 weight 손상·절단 | 배포 전 `weights_sha256` 불일치 | 해시 재계산 |
| **runtime 번들을 `merged`로 오표기** | **`inspect_weights`** — `o_lora` 텐서 존재 vs `attn_vec_merge` 선언 모순 시 거부 | 텐서를 실제로 지워야 함 |
| **fold 규칙 미상 (스탬프 이전 번들)** | **`inspect_weights` fail-closed** — 판별 불가면 export 거부 | `--assert-merge` 명시 (manifest에 "asserted, not derived"로 기록됨) |

**마지막 두 행은 실제로 겪은 변종이다** — §4.9. 우리 자신의 번들 `e7_bundle_v1_fixed`가
병합되지 않았는데 `bundle_format: pytorch_lora_merged`를 달고 나갔고, 이전 manifest 검사는
그걸 **결함 번들과 구별하지 못했다.**

**주장이 증거를 이기지 못한다.** `_fixed`에 `--assert-merge head_summed`를 줘도
`inspect_weights`는 `o_lora` 텐서를 보고 `runtime`으로 판정한다. escape hatch는 증거가
**없을 때만** 열린다.

## 3.3 배포측 provenance

올바른 병합은 **산출물의 형태를 바꾸지 않으므로** manifest에
`"attn_vec_merge": "head_summed"`를 심고, 배포측이 **존재가 아니라 값을** 비교한다. `[J]`

| 케이스 | 결과 |
|---|---|
| 새 번들 | ✅ 통과 |
| 옛 번들 | 🔴 거부 (키 부재) |
| 값 위조 `'folded'` | 🔴 거부 (불일치) |

⚠️ **존재 검사만 두면 변환기가 되돌아간 번들을 통과시킨다.**

🔴 **2026-08-16 정정 — 이 검사는 3-상태 공간에 2-상태 판정을 건다.** 실제 산출물은 세
가지다: ordinary fold / derived fold / **미병합 runtime**. 그런데 `e7_bundle_v1`(결함)과
`e7_bundle_v1_fixed`(runtime)의 **manifest가 byte 단위로 동일**하다 — 둘 다
`bundle_format: pytorch_lora_merged`이고 둘 다 `attn_vec_merge` 키가 없다. 위 표의
"옛 번들 → 거부"는 runtime 번들도 함께 거부한다(안전한 방향의 false reject). 하지만
**결함 번들과 runtime 번들을 서로 구별하지는 못한다.** 상세·조치는 **§4.9**.

## 3.4 게이트의 한계 (scope로 명시할 것)

### 허용오차가 정책 수준에서 무엇을 보장하나 `[R]`

게이트는 연산자 하나에서 `1e-5`로 통과시키고 최대 `1.5e-06`을 기록한다. 그런데 corrected
번들과 runtime 번들의 **정책 출력** 차이는 `0.0025`다 (§4.9). **400배 차이가 나므로
"게이트를 통과해도 정책 오차는 보장 안 되는 것 아니냐"는 질문이 정당하다.** 이야기 대신
분해해서 측정했다 — 18 블록 전부:

| 성분 | 크기 | 무엇의 성질인가 |
|---|---|---|
| fold 자체 (float32) | **7.04e-07** | 병합 규칙. 게이트가 재는 것 |
| **`W + dW`의 bf16 저장** | **1.66e-03** | **체크포인트 dtype** |
| base weight 단독 bf16 재양자화 | **0.00e+00** | — |

**base 단독이 정확히 0인 게 핵심이다.** base는 이미 bf16으로 저장돼 있어 재양자화가
무연산이다. 표현 불가능해지는 것은 **합** `W + dW`다. runtime 번들은 `W`, `A`, `B`를
따로 두고 추론 시점에 더 높은 정밀도로 수축하지만, 병합 번들은 **더한 결과를 양자화**한다.

```
bf16 저장 오차 / fold 오차 = 2360배
bf16 저장 오차 1.66e-03  ~  정책 수준 차이 0.0025      같은 자릿수
```

**게이트는 fold를 bound한다. 저장·깊이·적분은 bound하지 않으며, 한 적도 없다.** 그것들은
체크포인트 dtype과 모델의 성질이고, **올바른 어떤 fold에 대해서도 동일하다.** 결함 번들의
차이는 chunk당 4.5767°이고 이건 fold 오차다 — 그 둘을 섞으면 안 된다.

부수적으로 이건 §4.9에서 `o_proj` 재구성 잔차가 두 번들·세 레이어에서 **1.66e-03으로
동일**했던 것과 정확히 같은 수다. 서로 독립적으로 같은 값에 도달했다.

⚠️ **따라서 병합은 정확성과 무관한 비용을 하나 갖는다.** runtime 번들이 어떤 병합
번들보다도 약간 더 충실하다 (1.66e-03만큼). 이건 §4.7의 지연 비용과 별개의 축이고,
논문에서 "정확성이 공짜다"라고 쓸 때 **지연에 대해서만** 참이라고 한정해야 한다.


게이트는 **식이 서술하는 2단 수축**에 대해 fold를 검증한다. 런타임이 그게 아니면
(예: 두 단계 사이 비선형) 등가 weight가 존재하지 않고, 모든 folding 규칙이 뭔가를 반환하며,
게이트는 통과시킨다. **올바르게 서술된 어댑터의 잘못된 fold를 잡지, 서술 자체가 틀린 경우를
잡지 않는다.** `[R]`

---

# C4 — 평가: 합성 연산자에서 실제 로봇까지

**논문 §6 대응** — 문서 절 번호는 시간순이라 논문 순서와 다르다. 매핑을 여기 고정한다.

| 논문 | 제목 | 이 문서 | 무엇을 주장하나 |
|---|---|---|---|
| §6.1 | OpenPI operator robustness | 4.1 앞부분 (property, 2,160) | 실제 어댑터 6종에서 rank·heads·dim·alpha·dtype에 무관하게 정확 |
| §6.2 | Structural coverage | 4.1 뒷부분 (topology 15 / 2,700) + proposition_test | **일반성 주장이 아니라 증명–구현 일치 주장이다.** 식은 내가 썼으므로 사전등록이 아니다 |
| §6.3 | External operator coverage | **4.8** (6 lowering / 3 프로젝트 + Table 2) | out-of-sample. 술어는 이 식들을 읽기 전에 확정됨 |
| §6.4 | Baseline comparison | 4.2 (Table 1) + 4.8 (Table 2) | 커버리지 차이이지 정확도 차이가 아님 |


## 4.1 합성 연산자 family `[R]`

| 테스트 | 규모 | 최대 상대오차 | 실패 |
|---|---|---|---|
| property (openpi 실제 어댑터 6종 × rank·heads·dim·alpha·dtype) | **2,160 configurations** | 5.8e-07 | 0 |
| topology (**15 식 / 4 orphan set / 9개는 openpi 밖**) | **2,700 cases** | 9.9e-07 | 0 |
| 증명–코드 일치 | 15 식 | — | 위반 0 |

| `O` | 식 | cases | 최대 rel |
|---|---|---|---|
| `∅` | `BTD,NDH->BTNH` `BSD,2KDH->2BSKH` `BSD,3KDH->3BSKH` `BTF,FD->BTD` `BTD,GDF->GBTF` `BTD,GKDF->GKBTF` `BTD,DNH->BTNH` | 1260 | 1.7e-07 |
| `{N}` | `BTNH,NHD->BTD` `BTD,NDH->BTH` `BTNH,HND->BTD` `BTND,NDH->BTH` | 720 | 3.5e-07 |
| `{K}` | `BTKD,KDH->BTH` `BSKD,KDH->BSH` | 360 | 3.3e-07 |
| `{N,K}` | `BTNKH,NKHD->BTD` `BTNKD,NKDH->BTH` | 360 | 9.9e-07 |

**대조군이 더 중요하다.** 일반 규칙은 술어가 safe라고 한 7개에서 정확(≈9e-08)하고,
아니라고 한 8개에서 **≈1.0으로 틀린다.** 15개 topology 전부에서 술어가 측정과 일치한다.

⚠️ criterion의 유용성에 대한 증거이지, `O ≠ ∅`면 항상 깨진다는 정리가 아니다. 특정
`A, B`가 우연히 일치할 수 있다.

⚠️ **예측 순서 — 여기서는 사전등록이라고 부를 수 없다.** 15개 식은 내가 술어를 쓴 뒤에
내가 만들었다. 술어가 맞을 식만 골랐다는 반론을 이 표만으로는 배제하지 못한다.
그 반론을 닫는 것은 **§4.8**이다 — 남이 이미 배포한 lowering을, 읽기 전에 확정된 술어로
채점한다. 4.1은 커버리지, 4.8은 out-of-sample.

## 4.2 대안 대비 (Table 1) `[R]`

| | exact | 조용히 틀림 | 규칙 없음 | 적용 불가 |
|---|---:|---:|---:|---:|
| `W + A@B` | 6 | **7** | 0 | 2 |
| flatten · matmul · reshape | 6 | **6** | 3 | 0 |
| 이름 dispatch (선행 PR) | 6 | 0 | **9** | 0 |
| 같은 규칙, 위치 기반 | 5 | **2** | 6 | 2 |
| **equation-derived (본 작업)** | **15** | **0** | **0** | **0** |

**선행 규칙은 틀리지 않는다 — 불완전하다.** 이름으로 dispatch하면 openpi의 6개에서 전부
정확하고 나머지 9개에 대해 할 말이 없을 뿐이다. 차이는 정확도가 아니라 **커버리지**다.
확장하려면 사람이 식을 읽고 분기를 추가해야 하고, **그게 실패한 지점이다** — 빠진 분기가
출력 투영이었고 우리 변환기는 10주간 그 분기 없이 돌았다.

**식 없이 일반화하면 틀린다.** head-sum을 이름 대신 위치로 적용하면 — 식을 안 읽고
기계적으로 확장할 수 있는 유일한 방법 — 일반 규칙이 이미 처리하던 `BTD,NDH->BTNH`를
rel 1.7로 망가뜨린다.

```
BTD,NDH->BTNH    N 이 out 에 있음   →  배치   →  합산하면 안 됨
BTNH,NHD->BTD    N 이 out 에 없음   →  수축   →  합산해야 함
```

**두 식의 `N`은 같은 위치, 같은 shape다.** 위치만으로는 구별 불가능하고, 그 구별은 식에만
있다.

외부 어댑터에 같은 대안들을 적용한 결과는 **§4.8 Table 2**.

## 4.3 다단계 flow 적분 — 오차가 증폭된다 `[R]`

이 모델의 action head는 **10-step Euler flow integrator**다. 6% 수준의 weight 오차가
분류기에서는 무시되지만 여기서는 발산한다.

**★ 2026-08-16 재측정** — 구 수치(`0.276 / 1.602 / 0.018 / 0.009`)는 관측 수·시드·기준이
기록되지 않아 **재현 불가**였다. 조건을 산출물에 동봉하는 스크립트로 다시 쟀다.

```
경계 ① · [R] RTX A5000 · 24 관측(8 에피소드 × 3 지점) × 5 고정 noise × 4 step수 × 3 팔
= 1,440 추론 · seed 20260816 · 기준 = runtime 팔 · commit 3896746
examples/e7/measure_flow_amplification.py  →  /home/billy/26kp/flow_amp.json
```

runtime 팔 대비 상대오차(관측별 rel의 p05…p95 동반):

| steps | **ordinary** rel (p05–p95) | **derived** rel (p05–p95) | 분리비 |
|---|---|---|---|
| 1 | 0.4767 (0.280–0.937) | 0.0069 (0.0044–0.0103) | **69×** |
| 2 | 0.4696 (0.321–0.936) | 0.0046 (0.0028–0.0063) | **102×** |
| 5 | 0.5891 (0.395–1.064) | 0.0028 (0.0019–0.0043) | **210×** |
| 10 | **0.6305** (0.416–1.105) | **0.0021** (0.0014–0.0032) | **300×** |

```
ordinary  1→10   ×1.32  (커진다)          derived  1→10   ×0.30  (수렴한다)
두 팔의 분리비   1→10   ×4.35             69 → 102 → 210 → 300  단조
```

**적분은 절대 오차를 키우기보다 두 팔을 벌린다.** derived는 스텝이 늘수록 수렴하고
(0.0069 → 0.0021, cos 1.00000) ordinary는 커지며(0.4767 → 0.6305, cos 0.885 → 0.815),
그 결과 분리비가 **단조 증가**한다. 이게 구 표가 말하려던 것의 정확한 형태다.

> ⭐ **주장**: *적분형 action head는 단일 forward 정책보다 배포 수치 오차 허용치가 낮다.*
> 1-step에서 이미 69배이던 두 fold의 차이가 10-step 적분을 거치며 **300배**로 벌어진다.
> 분류기 한 번의 forward였다면 같은 weight 오차가 이만큼 벌어지지 않는다.

🔴 **구 수치 대비 — 증폭 배율이 과장돼 있었다.** 구 표는 `0.276 → 1.602`(×5.8)였으나
기록된 조건 하에서는 `0.4767 → 0.6305`(×1.32)다. 1-step 오차는 반대로 과소평가돼 있었다.
**방향(ordinary 증가 / derived 수렴)은 재현되고 배율은 재현되지 않는다.** 구 조건을 알 수
없으므로 화해시키지 않고 **대체**한다(§10).

⚠️ **E6 행은 뺐다.** `1.144 / 2.010 / 0.037 / 0.023`도 같은 미기록 측정에서 나왔다. E6
대조군 주장(§4.4)은 재측정 전까지 **정성적으로만** 쓴다 — "E6에서도 같은 방향이 나왔고
한 번의 수정이 둘 다 닫았다"까지.

## 4.4 두 embodiment — 대조군 `[R]`

| | 로봇 | 태스크 | 카메라 | 수정 전 10-step |
|---|---|---|---|---|
| E7 | xArm6 | 책 삽입 | 3슬롯 | 1.602 |
| **E6** | Dobot E6 | 오렌지 박스 pick-place | 2슬롯 | **2.010** |

**E6가 더 심하게 갈라졌고 한 번의 수정이 둘 다 닫았다.**
⇒ 3카메라 스테이지 특유의 문제가 아니라 **변환 결함**임을 배제 논증으로 세운다.

## 4.5 배포 거동 — paired, 번들만 변수 `[P]`

동일 config / tasks / norm_stats / 848 텐서 키·shape / stock code / seed 20260814.
**action-magnitude 5층 × 10개 = 50 입력**, 입력당 **10 draw**, 두 번들에 같은 시드.

**궤적 복원** (누적 s 스텝 예측 vs 실제 미래 궤적, 중앙값)

| 스텝 | 결함 cos | 병합 cos | 복원율 |
|---|---|---|---|
| 1 | 0.759 | **0.906** | 61.0% |
| 8 | 0.724 | **0.887** | 59.2% |
| **16** | **0.756** | **0.947** | **78.3%** |

```
cos 중앙 (16스텝 전체)     0.727  →  0.899        평균 복원율 65.8%
```

**분포 지표** (paired bootstrap 95% CI, B=10,000)

| 지표 | 결함 | 병합 | 95% CI |
|---|---|---|---|
| **샘플 노이즈(°)** | 4.904 | **2.448** | **[−2.949, −2.014]** |
| cosine | 0.441 | **0.562** | **[+0.037, +0.212]** |
| 부호일치 | 0.670 | **0.763** | **[+0.033, +0.157]** |
| 편향(°) | 6.153 | **4.874** | **[−1.967, −0.600]** |

**phase별 궤적 방향** (16스텝 누적 cos)

| phase | n | 결함 | 병합 |
|---|---|---|---|
| approach | 12 | +0.986 | **+1.000** |
| lift | 6 | +0.897 | **+0.954** |
| carry | 10 | +0.819 | **+0.949** |
| **insert** | 5 | **+0.359** | **+0.955** |
| release | 7 | +0.626 | **+0.933** |

**삽입 구간이 가장 크게 회복된다** (+0.359 → +0.955) — 태스크의 핵심 구간이다.

⚠️ 이 절의 수치는 이전 세션 산출이고 현 세션에서 재현하지 않았다. **논문 투고 전
산출 스크립트와 로그를 확정할 것.**

## 4.6 실제 로봇 — 계약 위반이 물리 거동이 된다 `[J]`

**시연 119개의 관절 봉투**를 기준으로 각 롤아웃이 학습 분포 밖으로 나갔는지 측정.

| 번들 | run | 봉투 안 | 최초 이탈 | 최대 이탈 |
|---|---|---|---|---|
| **결함** | run5 | **1.2%** | **6.3 s** | **j6 +75.2° 초과 (도달 +182.8°)** |
| 병합 | run42·43·47·48·49 | **전부 100%** | — | — |

시연 j6 범위는 `[−70.7, +107.6]`인데 **결함 번들은 +182.8°까지 감았고 롤아웃의 98.8%를
분포 밖에서 보냈다.**

**파지점까지 거리** (시연 119개 파지 TCP 중앙값 기준, 산포 x±10.9 / y±22.9 / z±7.8 mm)

| 번들 | 3.5 s | 10 s | 20 s | 최근접 |
|---|---|---|---|---|
| **결함** run5 | 595 mm | **636 mm ↑** | 603 | 547.6 |
| **결함** run3 | 692 | 609 | 424 | 357.1 |
| 병합 run14 | 279 | 196 | **115** | **54.5** |
| **병합 + 앵커** (n=5) | ~96 | 45~64 | **37~50** | **3.6 ~ 44.9** |

**결함 번들은 시간이 갈수록 목표에서 멀어졌다** (595 → 636 mm).

⇒ 계약 위반이 **관절 공간 이탈 · 목표 이탈 · 태스크 실패**로 나타나고, 수정으로
**봉투 안 100% · 파지점 3.6 mm**로 회복된다.

## 4.7 비용 — 정확성이 공짜다

동일 프레임워크(PyTorch)·프로세스·GPU. warm-up 100 / 측정 500, 타이머 앞뒤
device synchronize, batch 1, horizon 16, noise 고정, compile 비활성.
**다른 것은 `attn_vec` 어댑터의 표현 방식뿐.**

| | A 런타임 어댑터 | B 잘못된 fold | **C equation-derived** |
|---|---|---|---|
| **RTX A5000** mean `[R]` | 176.67 ms | 163.22 | **163.95** |
| p50 / p95 / p99 | 176.28 / 180.90 / 182.35 | 162.85 / 166.50 / 169.15 | 163.54 / 167.87 / 170.06 |
| **sd** (n=500) | **2.14** | **1.67** | **2.10** |
| peak | 7.12 GiB | 7.11 | 7.11 |
| **Jetson AGX Orin** mean `[J]` | 2957.3 ms | 2817.7 | **2812.6** |
| 정확 | 기준 | cos 0.72172 ✗ | **cos 1.00000 ✓** |

```
C − B    RTX  +0.73 ms (+0.45%)      Jetson  −5.1 ms (−0.18%)
A → C    RTX −12.71 ms (−7.2%)       Jetson −144.7 ms (−4.9%)
```

🔴 **2026-08-16 통계 정정 — "둘 다 sd 안"은 틀린 통계였다.** 개별 호출의 sd(≈2 ms)와
**평균의** 차이를 비교한 것이다. n=500이므로 평균의 SE는 sd/√500 ≈ 0.08~0.10 ms이고:

```
C − B = +0.73 ms      SE(diff) 0.120      t = 6.1      95% CI  +0.49 … +0.97 ms
```

**분해 가능하다.** "노이즈 안"이라고 쓸 수 없다. 정확한 진술은 두 가지다:

1. **크기**: +0.45%이고 개별 호출 sd의 **0.35배**다 — 분해는 되지만 배포상 무의미하다.
2. ⚠️ **귀속 불가**: A·B·C를 **한 프로세스에서 순차 측정**했으므로 0.7 ms의 계통 차이를
   fold 때문이라고 단정할 수 없다(클럭·열 드리프트와 교락). 귀속하려면 조건 순서를
   무작위 교차해야 한다. **하지 않았으므로 주장하지 않는다.**

논문의 하중은 여기 걸려 있지 않다. 걸려 있는 것은 **A → C의 −12.71 ms (−7.2%)**이고,
이건 측정 분해능의 100배라 순서 교락으로 설명되지 않는다. 즉 *"정확성이 공짜다"*는
**런타임 어댑터 대비**로 말해야 하고, naive fold 대비 0.45%는 부록으로 내린다.

정확성(A 기준, 같은 실행에서 측정) `[R]`:

```
                rel      cos     norm ratio   max |Δ| deg
B naive      0.7751  0.72172       1.0706        1.0742
C derived    0.0022  1.00000       0.9990        0.0042
```

> ⭐ **주장**: *"더 빠른 folding"이 아니라 — **static folding의 inference-cost advantage를
> 유지하면서 tensorized adapter의 source semantics를 보존한다.*** 두 하드웨어에서 독립
> 확인됐다.

⚠️ **B는 진폭 감소가 아니라 방향 붕괴다.** 노름은 오히려 7% 크고 cos가 0.72다.

---

## 4.8 외부 구현 대조 — 아무도 적어두지 않은 불변식 `[R]`

*(논문 §6.3. 4.1은 내가 쓴 식, 4.8은 남이 이미 배포한 식.)*

### 결론 먼저

> **공개 JAX einsum-LoRA 생태계에 weight fold 참조 구현이 존재하지 않는다.**
> 접기를 시도하지 않은 구현들은 문제를 **회피**했고, 실제로 시도한 유일한 공개 구현은
> **무너졌다.** 그리고 안전한 쪽조차 **어디에도 적혀 있지 않은 불변식**에 기대고 있다 —
> up-projection에 수축 label이 남지 않는다는 것. 그게 성립하는 이유를 명시한 저장소가
> 없고, 깨졌을 때 잡아낼 테스트도 없다.

이건 openpi 버그 리포트가 아니라 **관행이 모르고 기대고 있는 조건의 발굴**이다.

**분모를 정확히 쓴다.** "`O ≠ ∅`가 되는 건 openpi 하나뿐"은 *위험 사례가 희귀하다*가
아니다. **fold를 실제로 시도한 공개 구현이 하나뿐이었고, 그 하나가 무너졌다**는 뜻이다.
나머지는 안전한 게 아니라 **시도하지 않았다.**

### 왜 이 대조가 필요한가

4.1·4.2의 15개 topology는 **내가 만든 식**이다. 술어가 유용하다는 증거는 되지만, 술어가
**이 저장소의 성질인지 einsum-LoRA의 성질인지**는 가르지 못한다. 가르는 방법은 하나 —
남들이 이미 배포한 lowering을 손대지 않고 가져와 `O`를 계산하고, 판정이 그 코드가 실제로
하는 일과 맞는지 본다. **술어는 이 식들을 읽기 전에 확정되어 있었다.**

### 판별표 — 같은 층, 세 lowering, 두 판정

X1·X3·X5는 **같은 층**이다. head 축을 수축하는 attention 출력 투영, base 식까지
문자 단위로 같다 (`BTNH,NHD->BTD` / `btnh,dnh->btd`). 대조가 성립하는 건 이 세 행이다.

| | 출처 | 1단 (down) | 2단 (up) | `O` | derived | ordinary | 왜 |
|---|---|---|---|---|---|---|---|
| **X1** | openpi | `BTNH,NHL->BTL` | `BTL,`**`N`**`LD->BTD` | **`{N}`** | 3.3e-16 | **6.2e-01** | rank label을 weight 문자열에 **치환** → 수축 label `N`이 up에 남음 |
| **X3** | gemma | `BTNH,NHr->BTr` | `BTr,rD->BTD` | `∅` | 3.2e-16 | 3.2e-16 | label을 역할별로 **분할** → up에 rank+출력 label만 |
| **X5** | axlearn | `btnh,rnh->btr` | `btr,rd->btd` | `∅` | 2.7e-16 | 2.7e-16 | down이 head 축 둘을 rank로 **흡수** → up이 평범한 행렬 |

**fold가 안전한지는 층의 성질이 아니라 어댑터를 어떻게 내렸는지의 성질이다.** 층 이름도,
base 식도, 텐서 shape도 같은데 판정이 갈린다. 4.2에서 "위치로는 구별 불가능"이라고 한 것의
외부 확증이다.

**그리고 X3·X5 어디에도 그 이유가 적혀 있지 않다.** gemma의 역할 분할
(`_einsum_utils.py`의 `in_dims`/`out_dims`/`untouched_dims`)은 분명히 **의도된 설계**다.
다만 그 설계의 **진술된 목적은 올바른 forward를 만드는 것**이지 fold 가능성이 아니다.
`_einsum_utils_test.py`는 세 예제에 대한 **문자열 동등성만** 검사하고, `O = ∅`이라는
구조적 불변식은 어디서도 진술되지 않는다.

⚠️ **주어를 정확히 쓸 것.** "gemma가 이 불변식을 보호하지 않는다"고 쓰면 정당한 반문이
온다 — *수행하지도 않는 연산의 불변식을 왜 gemma가 보호해야 하나?* 맞는 말이다. 주어는
gemma가 아니라 **downstream 소비자**다:

> gemma 자체는 fold를 수행하지 않으므로 이 불변식을 보호할 의무가 없다. 문제는 이 가중치를
> **접으려는 쪽**이 의존해야 할 조건이 소스 어디에도 기록되어 있지 않고, 상류에서 label
> 배치가 바뀌어도 **그 사실을 알 방법이 없다**는 것이다. `fuse_params()`가 미구현이라
> 수치로 실패할 테스트도 존재하지 않는다.

이게 "생태계에 계약이 없다"는 논문 주장과 정확히 맞물리는 형태다. 불변식은 성립하고 있지만
**계약으로 존재하지 않는다.**

### 보조 행 — 술어가 없는 문제를 만들지 않는다는 확인

| | 출처 | 연산자 | 1단 | 2단 | `O` | derived | ordinary |
|---|---|---|---|---|---|---|---|
| X2 | openpi | query 투영 | `BTD,NDL->BTNL` | `BTNL,NLH->BTNH` | `∅` | 1.4e-16 | 1.4e-16 |
| X4 | gemma | dense-general | `BTD,Dr->BTr` | `BTr,rNH->BTNH` | `∅` | 1.7e-16 | 1.7e-16 |
| X6 | axlearn | fused qkv | `btd,dsr->sbtr` | `sbtr,srnh->sbtnh` | `∅` | 2.0e-16 | 2.0e-16 |

X2가 특히 중요하다 — **같은 파일, 같은 규칙**인데 `O = ∅`다. 결함은 openpi의 lowering
규칙 전체가 아니라 그 규칙과 이 연산자의 조합에서 나온다.

**3개 프로젝트 6개 lowering, 판정과 측정의 불일치 0.**

> ⚠️ **표의 수치 출처 (필수 캡션).** 외부 연산자의 **runtime은 해당 저장소의 2단 정의를
> 그대로** 사용했다 (아래 심볼 표). **fold는 본 연구가 유도해 구현한 것이다.** gemma는
> weight fold를 제공하지 않으며(`fuse_params()` → `NotImplementedError`), axlearn·keras도
> 마찬가지다. 즉 `derived`/`ordinary` 열은 upstream에서 가져온 측정이 아니라, **upstream의
> forward를 기준으로 본 연구의 fold를 채점한 값**이다.
>
> ⚠️ **`O = ∅` 행에서 두 열이 소수점 끝까지 같은 이유.** 독립 측정 두 개가 우연히 일치한
> 게 아니다. **`O = ∅`이면 derived fold는 정의상 ordinary 병합과 동일한 연산으로
> 환원된다** (Corollary 1, §2.2). 같은 부동소수 연산을 두 번 부른 것이므로 bit 단위로 같은
> 게 정상이고, **다르면 그게 버그다.** 이 열들은 확인이지 증거가 아니며, 증거는 X1 행의
> 6.2e-01이다.

출처 (2026-08-16 확인):

| | 파일 · 심볼 |
|---|---|
| X1 X2 | `src/openpi/models/lora.py` :: `Einsum._make_lora_eqns` |
| X3 | `gemma/peft/_einsum_utils.py` :: `get_lora_einsum_str_and_shapes` (+ `_lora.py` :: `LoRAEinsumAdapter`) |
| X4 | `gemma/peft/_lora.py` :: `LoRADenseGeneralAdapter` |
| X5 | `axlearn/common/lora.py` :: `LoraMultiheadOutputAdapter` (`LoraDownMultiheadLinear._einsum_expr` + `Linear`) |
| X6 | `axlearn/common/lora.py` :: `LoraFusedQKVAdapter` (`LoraDownFusedLinear` + `LoraUpFusedLinear`) |

### Table 2 — 같은 대안들을, 각 프로젝트가 실제로 저장한 `A`·`B`에 적용

Table 1(4.2)은 openpi가 정의한 연산자에서 각 규칙이 뭘 하는지 물었다. 이건 **남이 저장한
텐서를 그대로 넘겼을 때** 뭘 하는지 묻는다.

**먼저 각 baseline의 원래 적용 범위를 명시한다.** 안 그러면 "적용 대상이 아닌 방법에 억지로
갖다 댔다"는 반박이 정당해진다.

| 규칙 | 원래 적용 범위 | 범위 밖에서의 거동 |
|---|---|---|
| naive `W + A@B` | `A`·`B`의 뒤 두 축이 `(in,rank)`·`(rank,out)`이고 앞 축은 배치로 일치 | shape 불일치면 크래시 |
| flatten·matmul·reshape | 위와 같되 앞 축을 하나로 접어도 되는 경우 | 앞 축이 불일치하면 크래시 |
| 이름 dispatch (선행 PR) | **저자가 분기를 써 둔 연산자에 한정.** 그 외에는 정의되지 않음 | 분기 없음 = `n/a` (설계대로) |
| 같은 규칙, 위치 기반 | rank label이 **정해진 위치**에 있다고 가정 | **기준 위치가 없으면 적용 불가** |
| equation-derived | 2단 einsum 쌍이 주어지는 모든 경우 | — |

특히 위치 기반 heuristic이 `shape`로 떨어지는 것은 **결함이 아니라 그 접근의 구조적
한계다.** gemma는 rank를 뒤에 두고 `(N,H,r)`, axlearn은 앞에 두고 `(r,n,h)`이므로
**가정할 기준 위치 자체가 존재하지 않는다.** `n/a`도 마찬가지로 이름 dispatch의 설계 의도
그대로다 — 그 규칙은 커버리지를 주장한 적이 없다.

| | 연산자 | naive `W+A@B` | flatten·matmul·reshape | 이름 dispatch | 같은 규칙, 위치 기반 | **equation-derived** |
|---|---|---|---|---|---|---|
| X1 | openpi 출력 투영 | **WRONG 6e-01** | **WRONG 6e-01** | exact | exact | **exact** |
| X2 | openpi query | exact | exact | exact | **WRONG 1e+00** | **exact** |
| X3 | gemma 출력 투영 | exact | shape | shape | shape | **exact** |
| X4 | gemma dense-general | shape | shape | n/a | shape | **exact** |
| X5 | axlearn 출력 투영 | shape | shape | n/a | shape | **exact** |
| X6 | axlearn fused qkv | shape | shape | n/a | shape | **exact** |
| | **exact / WRONG / n/a / shape** | 2 / **1** / 0 / 3 | 1 / **1** / 0 / 4 | 2 / 0 / 3 / 1 | 1 / **1** / 0 / 4 | **6 / 0 / 0 / 0** |

**WRONG 열을 먼저 본다 — 배포되는 실패는 그것뿐이다.** 일반 규칙은 X1에서 틀리고,
head-sum의 위치 기반 일반화는 X2에서 틀린다. 4.2에서 보인 그 쌍이다 — 같은 `N`, 같은 shape,
반대 처리.

**shape/n/a 열은 "이 규칙들이 틀렸다"가 아니다.** 위 범위표대로의 정상 거동이다. 이 표가
추가하는 것은 **그 범위들의 합집합이 실제 생태계를 덮지 못한다**는 관찰이다 — gemma·axlearn이
실제로 저장한 대로 `A`·`B`를 넘기면 5개 중 4개는 적용 대상 밖이다. 크래시는 X1의 조용한
실패보다 훨씬 낫지만 **여전히 fold가 아니다.** 누군가 식을 읽고 수축을 써야 하고, 그게
마지막 열이다.

**이름 dispatch가 가장 날카롭다.** X3의 base 식은 openpi의 것과 **문자 단위로 동일**하다
(`BTNH,NHD->BTD`). 이름으로 분기하는 규칙은 head-sum 분기를 발동시킨다 — 정답이 평범한
matmul인 어댑터에 대해. 여기서는 gemma의 `B`가 2차원이라 마침 크래시로 끝나지만, 그건
운이다. **이름은 lowering을 담지 않는다. 식 쌍이 담는다.**

### 형태가 아예 없어서 채점 못 한 것들

연산자는 만나지만 2단 einsum을 만들지 않으므로 위 표에 넣을 수 없다. **빠진 이유 자체가
결과다** — 이 class는 해결된 게 아니라 회피되어 있다.

| 프로젝트 | 위치 | 왜 |
|---|---|---|
| keras-team/keras | `keras/src/layers/core/einsum_dense.py` :: `EinsumDense.enable_lora` | 어댑터를 **weight 공간**에 정의 (`kernel_shape[:-1]+(rank,)` × `(rank,)+kernel_shape[-1:]`, `ops.matmul`로 병합). fold가 어긋날 runtime 쌍이 존재하지 않고, 어댑터를 만들 때 **식을 아예 참조하지 않는다.** |
| davisyoshida/lorax | `lorax/transform.py` :: `_check_dot_dimension_numbers` | **거부한다.** 수축 축이 2개 이상이거나 batch 축이 있으면 `Lorax only supports matmul` 경고를 내고 `w + b @ a` materialize로 폴백. `O ≠ ∅`가 될 수 있는 연산자를 fold하지 않는다. |
| huggingface/peft | `src/peft/tuners/lora/layer.py` :: `Linear.get_delta_weight` | `nn.Linear`/`Conv`/`Embedding`만 감싼다. 수축 축이 하나뿐이라 붙일 수 있는 모든 연산자에서 `O = ∅`. |
| google-deepmind/gemma | `gemma/peft/_tree_utils.py` :: `fuse_params` | **`raise NotImplementedError()`.** JAX einsum-LoRA의 레퍼런스 라이브러리에 weight fold가 아예 없다. |

마지막 줄이 이 작업의 위치를 가장 정확히 말한다. **가장 가까운 친척(같은 모델 계열, 같은
연산자를 docstring 예시로 쓰는 라이브러리)에서 fold 진입점이 미구현으로 남아 있다.** 참조할
정답이 없으니, fold가 필요한 사람은 각자 matmul 유추로 쓰게 된다. 우리가 그랬다.

### (supplementary) lowering이 얼마나 퍼졌는지 — 본문에 넣지 말 것

`_make_lora_eqns` GitHub code search (2026-08-16): **125 files / 142 distinct
repositories.** 확인한 것은 전부 openpi vendoring이며 독립 구현이 아니다.

**이 숫자가 가리키는 대상을 정확히 쓴다.**

- openpi를 vendoring한 저장소는 **openpi의 JAX 런타임도 같이 가져간다.** 런타임의 2단
  수축은 정확하므로 (§1.2), 이 저장소들은 **그 자체로는 결함이 없다.**
- 결함은 **PyTorch로 변환하는 순간** 발생한다. 따라서 142는 "결함이 퍼진 저장소 수"가
  아니라 **"변환을 시도하면 동일 경로를 밟게 되는 저장소 수"**다.
- 그리고 그중 몇 개가 실제로 변환하는지 우리는 모른다. 세지 않았다.

이 세 줄을 그대로 못 쓸 자리라면 **숫자를 빼라.** 지금 형태 이하로 줄이면 과장으로 읽힌다.
본문에는 넣지 않고 supplementary에만 둔다.

### 이 표가 말하는 것과 말하지 않는 것

- **말한다**: 술어가 "회피한 설계"와 "무너진 설계"를 가르는 바로 그 조건이고, 그 조건은
  이 식들을 읽기 전에 적혔다. `O = ∅`인 5개에서 일반 규칙이 정확하다는 것은 술어가 없는
  문제를 만들어내지 않는다는 확인이다 (단, 위 각주 — 그 두 열은 정의상 같은 연산이다).
- **말한다**: 안전한 구현들의 안전성이 **명시되지 않고 보호되지도 않는 불변식**에 의존한다.
  이게 논문의 주장이지, "openpi가 틀렸다"가 주장이 아니다.
- **말하지 않는다**: 결함이 널리 퍼져 있다는 것. 조사한 공개 구현 중 fold를 실제로 시도한
  것이 openpi뿐이다 — **모수가 1이고 실패가 1이다.** 이걸 "희귀하다"로 읽으면 안 된다.

재현: `uv run python examples/lora_fold_external_test.py`

## 4.9 번들 재분류 — `_fixed`는 세 번째 fold가 아니었다 `[R]`

**2026-08-16. 이전 판정을 정정한다.** `e7_bundle_v1_fixed`를 "ordinary도 derived도 아닌
제3의 상태 → rollout에서 배제해야 함"으로 적었었다. **틀렸다.** 그건 runtime 번들이다.

### 텐서 집합이 먼저 말한다

| 번들 | 텐서 | 크기 (bytes) | `o_lora_a/b` | sha256[:16] | 생성 |
|---|---|---|---|---|---|
| `e7_bundle_v1` | **848** | 7,234,983,616 | 없음 | `481038b50e0eb4fe` | 08-12 12:10 |
| `e7_bundle_v1_fixed` | **884** | 7,240,887,112 | **36개** | `9ce49845d2ac41ce` | 08-12 22:07 |
| `e7_bundle_v1_merged` | **848** | 7,234,983,616 | 없음 | `f648be200b6ca8f1` | 08-13 13:17 |

크기 차 **5,903,496 B**가 정확히 맞는다:

```
o_lora_a (8,256,16) bf16 =  65,536 B
o_lora_b (8,16,1024) bf16 = 262,144 B
합 327,680 × 18 layers   = 5,898,240 B   + 헤더 증가 5,256 B  = 5,903,496 B  ✓
```

### 가중치가 확정한다

layer 0·9·17에서 `o_proj.weight`를 재구성해 대조 (`base`는 `_fixed`의 값):

| 후보 | vs `v1` | vs `_merged` |
|---|---|---|
| `base` (미병합) | 1.85e-02 | 6.53e-02 |
| `base + ordinary` | **1.66e-03** | 5.95e-02 |
| `base + derived` | 5.93e-02 | **1.67e-03** |

잔차 1.66e-03이 **두 번들·세 레이어에서 동일**하다 — bf16 반올림의 서명이지 불일치가 아니다.

```
e7_bundle_v1         =  base + ordinary fold        DEFECTIVE
e7_bundle_v1_fixed   =  base (미병합) + 그래프 내 어댑터   RUNTIME (= 기준)
e7_bundle_v1_merged  =  base + derived fold         CORRECTED
```

`|dW_ord|/|W|` = 0.0184 / 0.0160 / 0.0149 (L0/L9/L17), `|dW_der|/|W|` = 0.0653 / 0.0707 /
0.0634. **이전에 "`_fixed` vs ordinary 0.0184"라고 적힌 수치는 `_fixed`가 base였기 때문에
나온 `|dW_ord|/|W|` 그 자체였다.** 제3의 fold가 아니었다.

### 정책 출력에서 확인 — 18 프레임 × 3 고정 노이즈

runtime 번들을 기준으로 (JAX와 동일하게 어댑터를 평가하는 유일한 조건):

| 번들 | rel | cos | max\|Δ\| (°) | chunk당 \|Δ\| (°) |
|---|---|---|---|---|
| `_fixed` (runtime) | 0 | 1.00000 | 0 | 0 |
| `v1` (ordinary) | **0.7398** | **0.83069** | **2.2718** | **4.5767** |
| `_merged` (derived) | **0.0025** | **1.00000** | **0.0141** | **0.0070** |

**`_merged` ≡ `_fixed`다.** chunk당 0.0070°는 bf16 잔차이며(§3.4에서 성분 분해),
`v1`의 4.5767°보다 **654배** 작다. 따라서:

> **`_fixed`로 돌린 rollout은 오염이 아니다.** 의미적으로 corrected 군에 속한다. 다만
> **산출물이 다르므로 paired 비교에서는 별도 라벨**이어야 한다 (§4.5 pairing 규칙).

### 🔴 우리 provenance의 구멍 — §3.3을 정정해야 한다

**`v1`과 `_fixed`의 manifest가 byte 단위로 동일하다.**

```
$ diff <(json v1/manifest.json) <(json v1_fixed/manifest.json)
(차이 없음)
```

둘 다 `"bundle_format": "pytorch_lora_merged"`라고 주장하고, 둘 다 `attn_vec_merge` 키가
**없다.** 그런데 하나는 결함 fold이고 하나는 미병합 runtime이다.

1. **`_fixed`의 `bundle_format`은 거짓이다.** 병합되지 않았는데 `pytorch_lora_merged`라고
   적혀 있다.
2. **§3.3의 검사는 3-상태 공간에 2-상태 판정을 건다.** 키가 있으면 통과, 없으면 "옛 번들"로
   거부 — 그래서 `_fixed`는 **의미적으로 정확한데도 거부**된다 (false reject). 안전한
   방향의 오류지만, **`v1`과 `_fixed`를 구별하지는 못한다.**
3. 이름도 함정이다. `v1_fixed`는 이름만 보면 교정본 같지만 교정본은 `v1_merged`다.

**조치 (변환기 수정 필요):**

```
manifest.attn_vec_merge ∈ { "head_summed", "runtime", "ordinary" }   ← 3-상태로
manifest.bundle_format  = "pytorch_lora_runtime"  (미병합 번들)
manifest.weights_sha256 = <model.safetensors 해시>                    ← 이름 의존 제거
```

**지금 당장 구별하는 방법 (젯슨용):** manifest를 믿지 말고 **텐서를 센다.**

```
884 tensors / o_lora_a 키 존재  → runtime  (= corrected 군)
848 + attn_vec_merge:head_summed → corrected
848 + 키 없음                    → DEFECTIVE
```

또는 sha256 앞 16자리로 직접 대조 (위 표).

### 🟡 젯슨에 물어야 할 것 — 이거 없이는 §4.6 통계를 확정할 수 없다

각 rollout이 **어느 해시**를 실행했는지. **manifest로 판별하지 말 것** — `v1`과 `_fixed`가
구별되지 않는다. 필요한 것:

| 질문 | 형식 |
|---|---|
| run별 번들 | `run_id → sha256[:16]` 또는 `run_id → 텐서 개수` |
| 특히 | 기존 "runtime arm" 그룹이 `_fixed`(`9ce49845`)를 쓴 게 맞는지 |
| 그리고 | "merged" 그룹 42/43/47/48/49가 전부 `f648be20`인지, 일부가 `9ce49845`인지 |

**시간 순서상 위험 구간이 있다.** `_fixed`(08-12 22:07)가 `_merged`(08-13 13:17)보다
**15시간 먼저** 만들어졌다. 그 사이에 돈 rollout이 있으면 `_fixed`다.

## 4.10 선언적 provenance는 검증되지 않은 provenance다 `[R]`

*(§4.9의 각주가 아니다. **논문의 명제가 한 층 위에서 그대로 재현된 사례**다.)*

### 같은 실패가 메타데이터 층에서 반복됐다

| | 원래 결함 (연산자 층) | manifest 결함 (메타데이터 층) |
|---|---|---|
| 형식 검사 | 키·shape·dtype 전부 통과 | manifest 존재, 필드 유효, 파싱 통과 |
| 로드 | strict 통과 | 통과 |
| 틀린 곳 | 연산자 **semantics** | 필드의 **값** |
| 탐지 | 표준 검사로 불가 | 표준 검사로 불가 |
| 발견 경로 | 값을 재서 | 값을 재서 |

`e7_bundle_v1_fixed`는 병합되지 않았는데 `"bundle_format": "pytorch_lora_merged"`를 달고
나갔다. **메타데이터 층에서 발생한 silent semantic mismatch다.** 우리가 §3.2에 "규칙을
아는 것과 강제되는 것은 다르다"고 써 놓고, 바로 그 다음 층에서 같은 실수를 했다.

**다음 단계의 교훈이 여기서 나온다:**

> **계약을 기록하는 것과 검증 가능하게 기록하는 것은 다르다.**

### 일반 원리

> **선언적 provenance는 검증되지 않은 provenance다. 주장을 산출물의 *내용*에 묶어야 한다.**

manifest는 weight 옆에 나란히 놓인 별개의 파일이므로 **그것이 서술하는 대상과 분리될 수
있다.** 분리되면 아무도 모른다. 고치는 방향은 두 가지고, 둘 다 필요하다:

1. **주장을 유도한다 (declare → derive).** 병합 상태를 선언하지 말고 **weight에서 읽는다.**
2. **주장을 내용에 묶는다 (content-addressed binding).** `weights_sha256`로 manifest의
   모든 주장이 그 바이트에 대한 것임을 고정한다.

`attn_vec_merge` 3-상태화는 **1의 한 사례**이고, content-addressed binding이 **일반
원리**다. 사례는 이 연산자에만 적용되지만 원리는 배포 계약 전체에 적용된다.

### 구현 `[R]` (2026-08-16)

**변환기** — 한 일을 사이드카가 아니라 **weight 안에** 찍는다:

```python
# examples/convert_jax_to_pytorch_lora_merged.py
weight_metadata = {"attn_vec_merge": "runtime" if attn_vec_runtime else "head_summed", ...}
safetensors.torch.save_model(pi0_model, ..., metadata=weight_metadata)
```

**export_bundle** — `inspect_weights()`가 **선언 대신 유도**한다:

```
o_lora 텐서 존재                      → runtime      (pytorch_lora_runtime)
없음 + metadata attn_vec_merge 스탬프 → head_summed  (pytorch_lora_merged)
없음 + 스탬프 없음                    → 🔴 export 거부 (판별 불가)
o_lora 존재 + 스탬프가 head_summed    → 🔴 export 거부 (자기모순)
```

`weights_sha256`·`weights_bytes`·`tensor_count`를 manifest에 싣고, **복사 후 다시 계산해
대조**한다 (잘린 복사본은 stale 해시가 정확히 숨기는 경우다).

**escape hatch는 정직하게.** 스탬프 이전 번들을 위해 `--assert-merge <state>`를 두되,
manifest에 `attn_vec_merge_provenance: "asserted by --assert-merge, not derived"`로
기록한다. **주장이 증거를 이기지 못한다** — `_fixed`에 `--assert-merge head_summed`를 줘도
`o_lora` 텐서가 보이면 `runtime`으로 판정된다.

**실제 세 번들에 대한 동작 `[R]`:**

| 번들 | `--assert-merge` | 판정 | provenance |
|---|---|---|---|
| `e7_bundle_v1` (결함) | — | 🔴 **거부** | — |
| `e7_bundle_v1_fixed` | — | `pytorch_lora_runtime / runtime` | derived from weights |
| `e7_bundle_v1_merged` | — | 🔴 **거부** (스탬프 이전) | — |
| `e7_bundle_v1_merged` | `head_summed` | `pytorch_lora_merged / head_summed` | **asserted, not derived** |
| `e7_bundle_v1_fixed` | `head_summed` | `pytorch_lora_runtime / runtime` | **derived** — 주장 무시됨 |

`_merged`가 거부되는 것이 **정상 동작이다.** 스탬프 이전에 만들어져 바이트만으로는 증명할
수 없다. §4.9의 재구성이 그것이 `base + derived`임을 보였으므로 `--assert-merge`로
grandfather하되, **manifest가 그 사실을 기록한다.**

⚠️ **기존 번들을 in-place로 재스탬프하지 않았다.** 해시가 바뀌면 젯슨에 요청한
run→해시 매핑이 깨진다.

### 논문에서의 취급

**숨기지 않는다.** 자기 시스템에서 **스스로 잡아낸 사례**로 제시한다 — 숨기면 안 걸릴
확률이 높지만 걸리면 치명적이고, 드러내면 명제의 일반성에 대한 증거가 된다. §3.2 게이트
실효성 표에 이 변종 두 행이 이미 들어가 있다.

## 4.11 출하 텐서 전수 대조 — 아무도 넣지 않은 526MB `[R]` `[J]`

세 번들 결함팔(A=`e7_bundle_v1`) · 런타임팔(B=`_fixed`) · 수정팔(C=`_merged`)의 848 텐서를
바이트 해시로 **전수** 대조했다. 학습서버와 젯슨이 **독립적으로 같은 결과**에 도달했다.

```
키 집합       동일 (848 = 848, 한쪽에만 있는 키 0개)
비트 동일     829
값이 다름      19  =  18 × gemma_expert…o_proj.weight   ← fold 결함 그 자체
                    +  1 × gemma_expert.lm_head.weight  ← 526,647,296 B
```

19번째가 예상 밖이었다. `lm_head`는 **호출되지 않는다**: expert는
`gemma_pytorch.py:70`에서 `GemmaForCausalLM(config=…)`으로 만들어지지만 forward는
`self.gemma_expert.model.forward(…)`만 타고, `logits = self.lm_head(…)`
(`modeling_gemma.py:694`)는 pi0 경로에서 한 번도 실행되지 않는다. 젯슨 설치본 소스에서도
`lm_head` 참조 0건으로 독립 확인했다.

그리고 **변환할 때마다 새로 뽑힌다**:

```
A−B  rel 1.415      A−C  rel 1.415      B−C  rel 1.415        각 std 0.020
```

세 쌍 모두 `rel ≈ √2` — 같은 분포에서 뽑은 서로 독립인 난수다.

| | |
|---|---|
| 크기 | 526,647,296 B = 출하 `model.safetensors`의 **7.28%** |
| 젯슨 가용 | 9.3 GB |
| 형식 검사 | 키 848개·shape·dtype **전부 통과** |
| 만든 사람 | 없음 — stock `GemmaForCausalLM` 생성자의 기본 동작 |
| 정책 수치 오염 | **없음**(미호출). §4.5·§4.7 수치는 유효하다 |

> ⭐ **주장**: *배포 경계는 "가중치가 맞는가"뿐 아니라 **"출하한 텐서가 forward에
> 도달하는가"**를 검사해야 한다.* 앞선 결함 넷은 우리가 만든 것이지만 이것은 아무도
> 만들지 않았고, 그래서 계약이 필요한 이유가 개별 실수가 아니라 **생태계 기본값**임을
> 보인다.

### 4.11a 경계 ② 게이트 실측 — 도달성은 실행만이 안다

전수 대조는 *다른* 텐서만 본다. 같은 값으로 죽어 있는 텐서는 안 보인다. 그래서 도달성을
직접 쟀다 — 실제 서빙 경로(`create_trained_policy` → `policy.infer`)를 한 번 돌리고 모든
모듈에 forward hook을 걸어 **진입한 모듈**을 기록한 뒤, 파라미터를 소유 모듈로 귀속시킨다.
도달성은 모듈 트리를 읽어서 알 수 없다 — `lm_head`를 죽게 만드는 것은 파라미터가 어디
매달렸는지가 아니라 **호출자가 어느 forward를 부르는지**이기 때문이다.

`examples/e7/audit_reachable.py`. 세 번들 모두 동일:

```
modules    847 entered / 859 present
tensors    847 reached / 1 never entered
on disk    7,234,983,616 B 중  526,647,296 B 미도달  =  7.28%

    526,647,296  paligemma_with_expert.gemma_expert.lm_head.weight
```

키·shape·dtype 검사를 전부 통과한다. **실행만이 본다.** 그리고 §4.11이 보인 대로 이 텐서는
매 변환마다 새 난수라, 젯슨 가용 9.3 GB에서 526 MB를 난수 보존에 쓰고 있었다.

#### 🔴 이 감사가 처음에 틀렸다 — tied weight

첫 실행은 `1.58 GB / 21.84%`를 보고했고 거기에 `paligemma.lm_head.weight`(1.05 GB)가
들어 있었다. **틀렸다.** PaliGemma는 `lm_head.weight`를 `embed_tokens.weight`에 **묶는다**:

```
저장된 키에 embed_tokens : 없음
safetensors metadata     : {embed_tokens.weight → paligemma.lm_head.weight}
```

`lm_head` **모듈**은 진입하지 않지만 같은 **storage**가 토큰 임베딩 테이블이고 매 forward가
읽는다. 파일에는 그 storage가 한 번만, `lm_head`라는 이름으로 담겨 있다. 지우면 모델이
깨진다. `state_dict()`를 이름 단위로 순회한 것이 중복 계산 + 오귀속을 만들었다.

수정: `data_ptr()`로 storage를 묶고, **그 storage를 가리키는 이름 중 하나라도** 진입 모듈
소유이면 도달로 판정한다. 메모리 합계도 8.53 GB → 7.47 GB로 내려가 tie가 확인된다.

> ⭐ **방법론 주장**: *도달성 감사는 이름이 아니라 storage 단위로 해야 한다.* 이름 단위
> 감사는 **없는 죽은 가중치를 발명한다** — 그리고 그 오탐은 "1 GB를 지워도 된다"는 형태로
> 나오므로 위험하다. 경계 ②를 세우는 쪽이 반드시 밟는 함정이라 논문에 적는다.

이 정정 자체가 경계 ②가 자명하지 않다는 증거다. 게이트는 **실행 + storage 동치**라는 두
가지를 모두 봐야 하고, 어느 하나만으로는 틀린 답을 낸다.

### 4.11b `weights_sha256`의 사정거리 — 동일성은 되고 재현성은 안 된다

같은 체크포인트 + 같은 fold 규칙으로 두 번 변환하면 `lm_head` 때문에 파일 해시가
**달라진다.** 따라서:

| 질문 | `weights_sha256` |
|---|---|
| 이 롤아웃이 **어느 산출물**로 돌았나 (동일성) | ✅ 유효 |
| 내가 **같은 것을 다시 만들었나** (재현성) | ❌ 무효 |

논문에서 이 둘을 구분해 쓴다. 재현성 주장에는 도달가능 텐서 부분집합의 해시가 필요하다.

### 4.11c 🔴 정정 — 학습서버 델타는 A를 복원하지 못한다

`e7_bundle_delta.safetensors`(81.4 MB, 54 텐서 = 18층 × {`o_lora_a`,`o_lora_b`,
`o_proj.weight`})가 젯슨의 75MB 역델타와 "같은 물건"이라고 학습서버가 판단했으나
**틀렸다.** layer0 `o_proj` 실측:

```
A vs B  1.8480%      A vs C  5.9342%      B vs C  6.5126%
B vs D  0.0000%   bitwise_equal = True        ← D의 o_proj는 B의 미병합 base W
```

세 값 `W` / `W + A@B`(A, 결함) / `W + A@(Σ_N B)`(C, 정상)는 서로 다르다. **D는 C→B 복원용,
젯슨 역델타는 C→A 복원용** — 서로 다른 산출물이며 둘 다 보존한다. 젯슨 복원 왕복 실측:
복원본 R vs A는 848개 중 `lm_head` 하나만 다르다(= forward 동치, 비트 단위 아님).

### 4.11d 계보 상단도 내용에 묶었다

manifest는 체크포인트를 **이름으로만** 지목하고 있었다(`config_name`/`exp_name`/`step`).
이름은 주장이다 — exp_name은 재사용될 수 있고 step 디렉터리는 덮어쓰일 수 있다. §4.10의
처방을 위쪽 경계에도 적용해 `export_bundle.py`에 `hash_params_tree()`를 넣고 manifest에
`source_checkpoint` / `source_params_sha256` / `source_params_bytes`를 찍는다.

```
E7  e7_grounded_v1/19999   11addc9c2edb1830…   4.95 GiB   (재실행 동일)
E6  v23/19999              0853d12b51f4f950…   4.95 GiB   (구별됨)
```

논문의 **"동일 checkpoint, 두 변환"** 주장을 지탱하는 근거는 이제 두 가지다:

1. 위 해시 — 지금 디스크에 있는 체크포인트의 내용
2. params 트리 **전체**의 최신 mtime이 `2026-08-12 10:42:03`으로, 세 번들
   (12:10 / 22:07 / 익일 13:17) **모두보다 앞선다** — 변환들 사이에 체크포인트가 쓰인 적 없다

세 기존 번들의 manifest에 이 값을 **소급 기입하지 않는다.** 소급 기입은 측정이 아니라
선언이고, 그것이 §4.10이 지목한 실패다. 위 두 근거를 로그에 남기는 것으로 갈음한다.

# 5. 변환과 별개인 두 문제

수정 후에도 파지가 완전히 안정적이지 않다. **변환 결함과 독립인 두 문제**를 측정했다.
이들은 논문의 contribution이 아니라 **다음 수집을 설계하는 근거**다.

## 5.1 그리퍼를 보는 카메라가 없다 `[R]`

파지 순간이 시각적으로 구별되지 않는다. 그리퍼 신호(`action[6]`)에 정렬해 측정:

```
                     닫히기 전       닫는 순간       z
exterior_1        2.262 ± 0.590      2.257       -0.01
exterior_2        3.481 ± 0.696      3.396       -0.12
```

**원인은 어둠이 아니다.** 접촉점 56×56 창은 프레임에서 가장 밝고 텍스처가 많다:

```
              휘도     그래디언트     프레임 전체
exterior_1   174.3       25.43        119 / 11.0
exterior_2   127.3       19.73        115 /  7.7
```

sham 대조 포함 분리 가능성 (leave-one-episode-out AUC, ridge read-out):

| | AUC frames | AUC diffs | peak lag | across/before |
|---|---|---|---|---|
| gripper close | 0.803 / 0.757 | 0.770 / 0.787 | −10, −8 | 0.94, 0.90 |
| **sham (같은 approach)** | 0.772 / 0.738 | **0.826 / 0.796** | −10, −10 | 0.21, 0.26 |
| sham (carry) | 0.498 / 0.555 | 0.449 / 0.507 | −2, +2 | 1.03, 0.98 |
| **lift (positive ctrl)** | 0.775 / 0.731 | **0.911 / 0.903** | +10, +9 | 1.44, 1.41 |

- sham(carry)이 우연 수준(0.449/0.507) → **검정 자체는 작동한다**
- gripper close는 **같은 운동 영역의 sham보다 낮다** → 기여 0
- lift는 positive control로 통과 → **특징이 약해서 못 잡은 게 아니다**

`label_image`는 책장 라벨 고정 카메라로 프레임간 변화가 1.235 상수, 파지와 무관하다.

> 논문 문장: *The grasp transition was measured to be unobservable in the collected views
> before the change. Against a sham event drawn from the same motion regime, the gripper
> close adds no separability (AUC 0.770/0.787 vs sham 0.826/0.796) and produces no peak in
> image change (0.94×, 0.90×), while the lift — the positive control on the same frames and
> features — separates at 0.911/0.903 with a peak at +9 frames and 1.4× the change.*

**카메라 배치 변경은 편의가 아니라 사전 측정에 근거한다.**

## 5.2 스크립트 리드인 `[R]` `[J]`

코퍼스 앞 구간이 플래너 구동이다. 속도 산포(across-episode)로 측정:

```
프레임      |v| j1    sd      rel      판정
  0..8      1.34    0.22    0.16     스크립트 (가속)
  8..48     1.75    0.17    0.09     스크립트 (등속)  ← 문제
 48..56     0.56    0.17    0.30     스크립트 (감속)
 56..64     0.007   0.002   ~0       정지 · 앵커 도착
 64..       0.21    0.12    0.55     사람 시작
```

**등속 구간이 1.75°/frame을 sd 0.17로 요구한다.** 정책 노이즈 2.2°. 12배 부족 —
학습 실패가 아니라 **요구가 불가능하다.**

```
0..56 제외 시   6,552 프레임 = 코퍼스 11.0%, approach 의 57%
```

정지 8프레임(56..64)은 남겨야 한다. 추론에서 스크립트 이동이 끝나면 팔이 정확히 그 상태로
멈춰 있고, 그게 정책의 첫 관측이어야 한다.

**로봇 결과가 이를 지지한다** `[J]`: 병합 번들 단독 최근접 54.5 mm → **병합 + 앵커 스크립트
(n=5) 3.6~44.9 mm.** 같은 번들, 같은 checkpoint, 앵커 이동만 추가.

**삽입 구간은 스크립트가 아니다** `[R]`: `carry` rel 1.07~1.71, `insert` rel 0.71~2.02 —
전부 사람 조작. `LEARNABLE_SOURCES`에 `waypoint_route`를 남긴 근거로 든 "버튼 누르면
플래너가 간다"는 이 코퍼스에서 일어나지 않았다. 즉 **"넣는 것"은 원래 배울 수 있는 데이터다.**

⚠️ 오프라인 teacher-forced split은 **결론을 내지 못했다** `[R]`. 두 band의 요구량 분포가
겹치지 않아(scripted median 17.29 vs operator median 2.63, p90 5.15) ratio 비교가 해석
불가능하다. 살아남은 비교는 부호 일치율뿐이다:

```
scripted   98.1%      50번에 1번
operator   82~84%     5번에 1번 관절이 반대 방향     (err/noise 1.8~2.9)
```

**로봇 결과가 오프라인 진단보다 강하다.** 앵커 가설은 실기로 지지됐다.

## 5.3 부수 — phase 라벨은 정상 `[R]`

```
close - label[grasp]      +15 프레임   IQR [+15, +15]
open  - label[release]     -2 프레임   IQR [-2, -2]
```

117 에피소드 전부 편차 0. 라벨이 그리퍼 신호에서 고정 오프셋으로 파생된 것이고,
`grasp` 구간은 "최종 접근 + 닫기" 0.94초를 뜻한다. **라벨링 문제 없음.**

---

# 6. RoPE (별개 결함) `[R]`

`self.to(bfloat16)`이 파라미터뿐 아니라 **버퍼**도 캐스팅하고, RoPE 주파수표 `inv_freq`가
버퍼다. bfloat16에서 0.15% 상대오차를 갖고 토큰 위치가 곱한다 — 984 토큰 시퀀스의
position 967에서 캐시된 key에 11.7%.

fold를 고친 뒤 재측정:

```
RoPE float32   1-step 0.0175   10-step 0.0086
RoPE bfloat16  1-step 0.0202   10-step 0.0110
```

**무의미하다.** 젯슨에는 stock으로 되돌리라고 권고했다. 수정 위치는 `gemma_pytorch.py`의
`to_bfloat16_for_selected_params` 안이다 (`modeling_gemma.py`가 아니다 — HDD로 넘긴 파일은
잘못된 것이었다).

⚠️ `@dynamic_rope_update`가 매 forward마다 복구한다는 코드 주석은 **거짓**이다. 그
데코레이터는 rope_type이 "dynamic"/"longrope"일 때만 디스패치하고 Gemma는 "default"다.

부수로 `gemma_pytorch.py`의 stray `import pytest`도 제거했다 (upstream 버그. 우리 venv엔
pytest가 dev 의존성으로 있어 안 터지고, 젯슨 venv에선 터진다). `pytest.Cache`는
`transformers.cache_utils.Cache`가 맞다.

**두 결함은 write-up에서 분리할 것.** fold가 원인이고, 이건 조사 중 옆에서 발견된 다른 버그다.

---

# 7. upstream 관계

| | |
|---|---|
| **Issue #958** | 2026-06-01, Ret1ehS (Nanjing University). 이 결함을 먼저 보고했고 **올바른 병합 규칙을 명시한다** — *"the runtime second einsum sums over the head dimension (N), so the equivalent merged weight uses `sum_N(lora_b)`"*. **규칙 자체는 본 작업의 기여가 아니다.** |
| **PR #960** | 2026-06-02. 여전히 **open, 미머지**. 구현은 `attn_vec`를 이름으로 아는 전용 함수에 `sum(axis=1)`을 하드코딩한다. 검증은 연산자 레벨 `max_abs`에서 끝난다. |
| **본 작업** | 규칙을 연산자 이름이 아니라 **식에서 유도**한 것, fold와 runtime이 불일치하면 변환을 중단하는 **게이트**, 그리고 잘못된 fold가 flow 적분·두 embodiment·실제 로봇까지 전파되는 과정의 **정량화**. |

`convert_jax_to_pytorch_lora_merged.py`는 2026-05-24 생성(KNDG01001)으로 #958보다 일주일
빠르지만, 그때 우리 코드는 틀린 규칙이었다.

**#960이 2026-06-02부터 open 상태였고, 규칙이 공개돼 있었고, 그럼에도 우리 번들은 10주간
틀린 채로 젯슨에 나갔다.** 정보가 있어도 사고를 막지 못했다. 검사만이 막는다 — 이것이
게이트의 논거다.

#958의 두 번째 지적(MLP은 alpha/rank 스케일링을 적용하지 않음)은 우리 config가 전부
`alpha = rank`라 1.0이어서 물리지 않는다. `fold_delta`가 `scaling`을 인자로 받으므로
`alpha ≠ rank`인 config가 오면 게이트가 잡는다.

기타: **#984** 어댑터 키 잔존 시 로드 실패시키자 — 같은 의도 / **#978** 정밀도 손실 —
배제됨(양쪽 float32 강제해도 소수점 셋째 자리까지 동일) / **#810** closed, 무관 /
**#840** 증상 부합하나 원인 미확정 / **#989** 해당 config는 LoRA 자체가 없음.

---

# D1 — Related work (학술 위치)

> ⚠️ **읽기 수준 표시.** 아래는 **abstract·검색 요약 수준**에서 확인한 것이다. `✔`는 원문
> abstract를 직접 확인한 항목, `○`는 검색 요약만 본 항목이다. **투고 전 `○` 전부 원문을
> 읽어야 한다.** 특히 D1.1의 "선행 조건 진술 부재"는 부정 주장이라 가장 위험하다.

이 작업이 서는 자리는 네 갈래의 **사이**다. 각 갈래는 이 문제의 절반씩만 다룬다.

## D1.1 LoRA와 merge 속성 — 조건은 있는데, 그건 *존재*의 조건이다

LoRA(Hu et al., ICLR 2022)의 핵심 판매 문구 하나가 **"추가 추론 지연 없음"**이고, 그건
전적으로 어댑터를 base weight로 **접을 수 있다**는 데서 온다 `○`. 접지 못하면 그 주장이
사라진다. 그래서 "언제 접을 수 있는가"는 이 문헌이 실제로 묻는 질문이고, **답도 있다**:

> **추론 시점에 선형이면 접힌다.** 학습 중에만 비선형인 방법(Type-1)은 추론에서 affine으로
> 환원되어 mergeable하고, 추론에서도 비선형을 유지하는 방법(CeRA 류, Type-2)은
> non-mergeable이다 `○`. DoRA는 magnitude를 분리하므로 병합 절차 자체가 달라진다 `○`.

**여기가 이 논문의 진입점이다.** 선형성은 **등가 weight의 존재**를 결정한다. 그런데 문헌
어디에도 **그 weight를 어떻게 구성하는가**가 행렬 밖에서 진술되어 있지 않다. 모두가 쓰는
구성은 `W + BA` 하나뿐이고, 그건 **수축 축이 하나일 때만** 옳다.

```
선형이다            → 등가 weight가 존재한다            (문헌이 답한 것)
W + BA 로 구성한다  → 수축 축이 하나일 때만 옳다        (아무도 안 적은 것)
```

openpi의 출력 투영 어댑터는 `x`에 대해 **완전히 선형**이다. 문헌의 조건을 통과한다.
그런데도 `W + A@B`는 그 어댑터가 아니다 (§4.8 X1, rel 6.2e-01). **존재와 구성이 갈리는
지점이 여기고, 이 논문은 구성 쪽에 있다.**

### D1.1a 부정 주장의 처리 — 퇴로가 아니라 프로토콜

"행렬 밖 구성 규칙을 진술한 선행 연구가 없다"는 D1에서 가장 반박당하기 쉬운 문장이다.
**부정 주장은 반증 불가라서 위험하다.** 표준 처리는 퇴로가 아니라 **검색 프로토콜을 명시**해
반증 가능한 주장으로 바꾸는 것이다.

```
"선행 연구가 없다"            반증 불가, 반례 하나에 논문이 흔들림
      ↓
"아래 절차로 N건을 검토했고    검증 가능, 반례가 나오면 프로토콜의 한계로 처리됨
 해당 진술을 찾지 못했다"
```

**supplementary에 이 형식으로 기재한다.**

| 항목 | 내용 |
|---|---|
| 기간 | 2021-06 (LoRA arXiv) ~ 2026-08 |
| venue | NeurIPS · ICML · ICLR · ACL/EMNLP · MLSys · POPL/PLDI/OOPSLA · ICSE/FSE/ISSTA/ASE + arXiv cs.LG/cs.PL/cs.SE |
| 질의어 | `LoRA merge weights`, `adapter fold base weight`, `mergeable adapter condition`, `LoRA einsum`, `tensor LoRA merge`, `low-rank adapter multi-head merge`, `attention output projection LoRA merge` |
| 코드 검색 | GitHub code search: `_make_lora_eqns`, `enable_lora` + `einsum`, `lora` + `einsum_str` |
| 포함 기준 | 어댑터를 base weight로 접는 **구성 규칙**을 진술한 것 (조건만 진술한 것은 별도 집계) |
| 제외 기준 | 병합 *성능*만 다룬 것, adapter 합성/라우팅, 행렬 층만 다루는 것 |
| 기록 | 검토 건수 / 포함 / 제외 / 경계 사례를 표로 |

**현재 진척 (2026-08-16 실측):**

| | 수행 | 결과 |
|---|---|---|
| 웹 검색 | 6 질의 | mergeability = **추론 시점 선형성**이라는 조건 진술은 발견. **행렬 밖 구성 규칙 진술은 미발견** |
| 원문 abstract | 2건 (`jajal`, `tenslora`) | TensLoRA는 병합을 다루지 않음 |
| 소스 코드 | 5 저장소 9 파일 | §4.8 |
| GitHub code search | 1 질의 | 125 files / 142 repos, 전부 openpi vendoring |

⚠️ **이건 아직 프로토콜이 아니라 정찰이다.** 위 표의 venue·기간을 실제로 훑은 게 아니라
일반 웹 검색 6건이다. **투고 전 위 프로토콜을 실제로 실행하고 건수를 기재해야 한다.**

**퇴로는 그대로 둔다.** 반례가 나오면 주장을 **"생태계 구현에 반영되어 있지 않다"**로
약화시킨다 — §4.8이 그 약한 버전을 이미 증명하므로 논문이 무너지지 않는다.

## D1.2 tensor-structured LoRA — 대상은 커지는데 fold는 따라오지 않는다

어댑터를 행렬이 아니라 **고차 텐서**에 붙이는 흐름이 있다. TensLoRA(Marmoret et al.,
arXiv 2509.19391) `✔`는 LoRA 갱신을 고차 텐서로 묶는 통합 프레임을 제시하고, head별
행렬을 새 축으로 쌓은 3차 텐서 `W₀ ∈ ℝ^(d×d_h×h)`에 텐서 분해를 적용하는 변형을 다룬다.
MTLoRA·MTL-LoRA 등 multi-task 계열도 축을 늘린다 `○`.

**TensLoRA abstract는 병합을 다루지 않는다** `✔`. 즉 **적용 대상은 정확히 우리 연산자
class로 넓어지는 중인데, 그 class에서 fold를 어떻게 하는지는 열려 있다.** 이건 우리
결과가 openpi 국소 사건이 아니라는 두 번째 근거다 (첫 번째는 §4.8).

## D1.3 tensor program rewrite 검증 — 기계는 있는데, 이 rewrite는 그 안에 없다

fold는 **einsum 그래프 위의 대수적 rewrite**다. 2단 수축을 1단으로 바꾸는 것. 이건 텐서
컴파일러가 하는 일과 **같은 종류의 변환**이고, 그 분야는 이미 이걸 검증한다:

| | 무엇 |
|---|---|
| TASO (SOSP'19) `○` | 검증된 연산자 명세로 그래프 치환을 자동 생성 |
| PET (OSDI'21) `○` | 부분 등가 rewrite + 보정 커널 |
| Tensat (MLSys'21) `○` | equality saturation 재구현. **의미 정확성 보장은 없음** |
| **TensorRight (POPL'25)** `○` | **임의 rank·size에 대해 텐서 그래프 rewrite를 자동 검증.** aggregated-axis로 축 개수가 무한한 경우를 다루고, XLA algebraic simplifier 규칙 175개 중 **115개를 일반형으로 증명**. 비교 대상 bounded 검증기는 18개만 표현 가능 |
| PolyJuice (OOPSLA'24) `○` | 텐서 컴파일러의 mis-compilation 버그 탐지 |

**우리 rewrite는 어느 rule set에도 없다.** 이유는 그게 컴파일러 안이 아니라 **응용 수준의
변환 스크립트 안**에 있기 때문이다 — 체크포인트를 JAX에서 PyTorch로 옮기는 코드. 컴파일러
IR을 통과하지 않으므로 TensorRight 류의 기계가 닿지 않는다.

⚠️ **D1.3이 지금 가장 취약하다.** 이 절의 인용이 전부 `○`(요약만)인데, "검증 기계가
닿지 않는 곳"이라는 **주장을 지탱하는 절**이다. 그 분야 리뷰어에게 요약 수준 이해는 바로
걸린다. **`○`로 남은 인용은 투고본에 넣지 않는다** — 읽거나 뺀다. 우선순위는
TensorRight > PolyJuice > TASO/PET/Tensat.

**대비를 정확히 쓴다.** TensorRight는 훨씬 강력한 도구다 — SMT, 임의 rank, 121개 규칙 표현.
우리는 그런 걸 만들지 않았다. 우리가 한 건 **이 한 rewrite family에 대해, 문자열에서 바로
읽히는 판정 가능한 술어**(`O`)와 그걸 강제하는 fail-closed 게이트다. 주장은 "더 낫다"가
아니라 **"검증 기계가 닿지 않는 곳에 이 rewrite가 있고, 거기에 맞는 값싼 술어가 있다"**이다.

## D1.4 모델 변환 실패 — 가장 가까운 갈래이고, 여기가 진짜 gap이다

Jajal et al., *Analysis of Failures and Risks in Deep Learning Model Converters: A Case
Study in the ONNX Ecosystem* (ISSTA'24, arXiv 2303.17708) `✔` — 개발자 설문 N=92,
PyTorch·TensorFlow의 ONNX 변환 이슈 N=200 분석. 원문 수치:

> **node conversion 단계가 결함의 ~75%**를 차지하고, **보고된 실패의 33%가 의미적으로
> 잘못된 모델**과 관련된다. 그리고 — **"의미적으로 잘못된 모델의 원인은 포착하기
> 어렵다(elusive)."**

마지막 문장이 이 논문의 위치다. **우리 사건은 정확히 그 33% 칸에 들어가는 한 사례이고,
그 elusive한 원인을 한 class에 대해 이름 붙인 것이다.**

관련: FetaFix (변환 결함 국소화·수리, arXiv 2312.15101) `○`, 그리고 프레임워크 간
차등 테스트 계열 — CRADLE(ICSE'19), LEMON, Audee, Muffin(ICSE'22), NNSmith(ASPLOS'23) `○`.

**그런데 이 계열의 방법이 우리 결함을 못 잡는다.** 이유가 중요하다:

1. **차등 테스트는 두 구현을 비교한다.** 여기서는 JAX 쪽 einsum도, PyTorch 쪽 matmul도
   **각자 정확하다.** 어느 연산자도 잘못 구현되지 않았다.
2. **결함은 두 구현 *사이*의 weight 변환에 있다.** 연산자 대응 문제가 아니라, 옮기기 전에
   수행하는 **대수적 재구성**의 문제다.
3. **기준으로 삼을 참조 구현이 없다.** ONNX 계열이 되는 건 양쪽에 정답 연산자가 있기
   때문이다. einsum-LoRA fold에는 **정답 구현 자체가 존재하지 않는다** — gemma의
   `fuse_params()`가 `NotImplementedError`다 (§4.8).
4. **shape·dtype·키가 전부 일치한다.** 구조적 검사가 전부 통과한다 (§1.2).

그래서 이 결함은 그 분야의 도구로 **탐지 대상이 아니었다.** 값을 비교하는 게이트를
직접 놓아야 했고, 그게 §3.2다.

## D1.5 한 문단 positioning (본문에 이 순서로)

> LoRA 문헌은 어댑터가 **언제** 접히는지 답한다 — 추론 시점 선형성. 그러나 **어떻게**
> 접히는지는 행렬 경우에 대해서만 정착되어 있고(`W + BA`), 어댑터가 다축 einsum 연산자에
> 붙는 순간 그 구성은 더 이상 fold가 아니다. 텐서 컴파일러 검증(TensorRight 등)은 이런
> 종류의 rewrite를 정확히 다루지만, 이 rewrite는 컴파일러가 아니라 응용 수준 변환
> 스크립트에 있어 그 기계가 닿지 않는다. 모델 변환 실패 연구는 이 실패 양식을 이미
> 측정했으나 — 보고된 실패의 33%가 의미적으로 잘못된 모델이고 그 원인은 "elusive"라고
> 기록되어 있다 — 원인을 특정하지 못했다. 우리는 그 elusive한 33% 중 **한 class에 대해**
> 판정 가능한 구조적 조건을 제시하고, 그 조건이 공개 구현들이 **명시하지 않은 채 기대고
> 있는** 바로 그 조건임을 보인다.

## D1.6 인용 목록 (bib 작성용)

| key | 항목 | 확인 |
|---|---|---|
| lora | Hu et al. LoRA. ICLR 2022 | `○` 원문 필요 |
| tenslora | Marmoret, Bensaid, Lys, Gripon, Leduc-Primeau. TensLoRA. arXiv:2509.19391 (2025-09-22, v3 2026-02-05) | `✔` abstract |
| loravariants | A Unified Study of LoRA Variants. arXiv:2601.22708 | `○` |
| dora | Liu et al. DoRA: Weight-Decomposed Low-Rank Adaptation. arXiv:2402.09353 | `○` |
| jajal | Jajal, Jiang, Tewari, Kocinare, Woo, Sarraf, Lu, Thiruvathukal, Davis. ISSTA'24. arXiv:2303.17708 | `✔` abstract + 수치 |
| fetafix | FetaFix. arXiv:2312.15101 | `○` |
| tensorright | Arora, Lu, Jain, Xu, Houshmand, Phothilimthana, Lesani, Narayanan, Srinivasa Murthy, Bodík, Sabne, Mendis. PACMPL 9(POPL), 2025. doi:10.1145/3704865 | `○` |
| taso | Jia et al. TASO. SOSP 2019 | `○` |
| pet | Wang et al. PET. OSDI 2021 | `○` |
| tensat | Yang et al. Equality Saturation for Tensor Graph Superoptimization. MLSys 2021 | `○` |
| polyjuice | PolyJuice. OOPSLA 2024 | `○` |
| gemma | google-deepmind/gemma `gemma/peft/` (§4.8) | `✔` 소스 |
| axlearn | apple/axlearn `axlearn/common/lora.py` (§4.8) | `✔` 소스 |
| lorax | davisyoshida/lorax (§4.8) | `✔` 소스 |
| openpi958 | openpi issue #958 (Ret1ehS, 2026-06-01) — `sum_N(B)`를 먼저 진술 | `✔` gh api |

**openpi #958은 반드시 인용한다.** §10에 적힌 대로 `sum_N(B)`는 우리가 발견한 게 아니다.
우리 기여는 그걸 **식에서 유도하고, 일반화하고, 게이트로 강제하고, 물리 거동까지 추적한**
것이다. 이 구분을 흐리면 D1 전체의 신뢰가 무너진다.

# 8. 게이트 현황 (2026-08-16)

| | | 근거 |
|---|---|---|
| ① 결함 인과성 | 🟢 | bundle-only paired + 실기 봉투/파지점 (10·10·30 rollout) |
| ② 수학적 원인 | 🟢 | Proposition 1 + Corollary 1 |
| ③ 일반 해법 | 🟢 | 변환기에 연산자 이름 0개 |
| ④ 정확성 보장 | 🟢 | 2,160 + 2,700 케이스 + A3 negative test |
| ⑤ 일반성 (내부) | 🟢 | 15 topology, 4 orphan set, 9개가 openpi 밖 |
| ⑤ 일반성 (외부) | 🟢 | **3개 외부 프로젝트 6 lowering, 불일치 0** (§4.8) |
| ⑥-A 실기 (기존 ckpt) | 🟡 | 봉투 1.2%→100%, 파지점 547.6→3.6 mm. **번들 재분류 완료(§4.9)이나 run→해시 매핑이 젯슨 측 미확인** |
| ⑥-B 독립 재현 | 🔴 | 새 카메라 배치 · 새 수집 대기 |
| ⑦ 대안 대비 | 🟢 | Table 1 + 외부 어댑터 Table 2 (§4.8) |
| ⑧-A 비용 (RTX) | 🟢 | +0.45%, sd 안 |
| ⑧-B 비용 (Jetson) | 🟢 | −0.18%, sd 안 |

**게이트에서 남은 것은 ⑥-B, 그리고 ⑥-A의 run→해시 매핑이다.** (게이트 밖 잔여는 §12.)

⑥-A를 🟢에서 🟡로 내렸다. **수치가 틀렸다는 게 아니라 출처가 확정되지 않았다는 뜻이다.**
§4.9가 번들 3종을 확정했고 `_fixed`가 오염이 아님(corrected 군)을 보였으므로 **최악의
시나리오는 사라졌다.** 남은 것은 각 run이 `f648be20`(derived)인지 `9ce49845`(runtime)인지
라벨링뿐이고, 둘은 정책 출력에서 rel 0.0025로 등가다.

⑤는 2026-08-16에 **외부 증거로 갱신됐다.** 이전에는 내가 쓴 합성 식만 있었고,
그건 술어가 유용하다는 증거이지 einsum-LoRA의 성질이라는 증거가 아니었다. §4.8은
손대지 않은 외부 lowering 6개에서 판정과 측정이 전부 일치함을 보인다.

## ⑥-B 설계 — 반드시 지킬 것

```
D_new (새 카메라 배치로 수집)
  ↓
Training seed S
  ↓
Checkpoint C_new          ← 하나만 학습한다
  ↓
 ┌──────────────┬──────────────┐
naive fold   proposed fold   source runtime
```

⚠️ **defective용과 proposed용 모델을 따로 학습하면 안 된다.** 차이가 conversion method
하나뿐이어야 한다. 새 학습의 역할은 인과 증명이 아니라 **독립 재현**이다 — 인과성은 같은
checkpoint 두 갈래 변환으로 이미 닫혔다.

## 순서

```
① 뷰 변경 후 파일럿 1~2 에피소드     ← 파지 가시성 재측정. 몇 분
② 통과하면 본 수집                   (변환기에서 0..56 스크립트 구간 제외)
③ RTX 새 학습 → 두 갈래 변환 → parity
④ Jetson paired robot trials
```

**①이 값싼 보험이다.** 117개 다 찍고 나서 "또 안 보인다"가 되면 사이클 하나를 통째로 잃는다.

## 하지 말 것

- 기존 데이터를 증강해 "새 데이터"처럼 쓰기
- 기존 데이터로 seed 3~5개 새 학습
- n=50을 n=100, n=500으로 늘리기
- topology를 30, 50개로 늘리기
- 새 method 추가

**지금은 새 novelty를 만드는 단계가 아니라 남은 증거를 닫는 단계다.**

---

# 9. 파일·커밋 색인

## 커밋

```
f5a1e7d   Derive the fold rule from the equation, and refuse a bundle that fails it
b259608   Test the fold rule on reduction structures openpi does not contain
401f92a   State and prove the rule the converter applies
038f73e   Make the two tests measure one list, and separate the proof from the code
3f29ebd   Measure the alternatives, and say where the prior rule actually stops
62b1fbf   Write down what was done, and what the measurements do not support
6bacb94   Keep the RoPE frequency table out of the bfloat16 cast
f5d47bb   Keep the head-coupled adapter at runtime instead of folding it into the weight
d24fb4a   Correct the reason the rope alias is moved
```

## 소스

| 파일 | 내용 |
|---|---|
| `src/openpi/models/lora.py` | `make_lora_eqns`, `orphan_axes`, `standard_merge_safe` |
| `examples/convert_jax_to_pytorch_lora_merged.py` | `ADAPTER_EQNS`, `fold_delta`, `assert_merge_parity`, `merge_lora_into_base` |
| `src/openpi/models/pi0_config.py` | `attn_vec_lora_runtime` (opt-in, 기본 False) |
| `src/openpi/models_pytorch/gemma_pytorch.py` | RoPE fp32 복구, `import pytest` 제거 |
| `.../transformers_replace/.../modeling_gemma.py` | `o_lora_a/b` 런타임 경로 |
| `.../transformers_replace/.../configuration_gemma.py` | o_lora 설정 필드 |
| `examples/e7/export_bundle.py` | manifest `attn_vec_merge` |

## 문서·테스트

```
docs/LORA_FOLD_PROPOSITION.md          Proposition 1, 증명, Corollary, Table 1
docs/E7_DEPLOYMENT_FIDELITY_LOG.md     이 문서 (§D1 related work 포함)
examples/lora_fold_property_test.py    2,160 configurations
examples/lora_fold_topology_test.py    15 topologies / 2,700 cases (FAMILY 원본)
examples/lora_fold_proposition_test.py 증명–코드 일치 (FAMILY import)
examples/lora_fold_baselines_test.py   Table 1
examples/lora_fold_external_test.py     외부 3개 프로젝트 6 lowering (§4.8)
```

## 번들

```
checkpoints/pi05_e7_grounded_lora/e7_grounded_v1/
  19999_pytorch_lora_merged           C  equation-derived  (배포본)
  19999_pytorch_lora_merged_NAIVE     B  ordinary fold     (게이트 우회로 재생성)
  19999_pytorch_lora_merged_RUNTIME   A  runtime adapter
```

---

# 10. 철회한 주장

### 🔴 2026-08-16 — flow 증폭 배율 `0.276 → 1.602` (×5.8)

**철회.** 산출 조건(관측 수·시드·기준 팔·스크립트)이 기록되지 않아 재현할 수 없었고,
조건을 기록한 재측정에서 `0.4767 → 0.6305`(×1.32)가 나왔다. **방향은 같고 배율이 다르다.**
E6의 `1.144 → 2.010`도 같은 이유로 철회하며, 재측정 전까지 §4.4는 정성 주장만 유지한다.
대체 수치와 그 조건은 §4.3 · `/home/billy/26kp/flow_amp.json`.

**교훈이 논문 안에 있다** — 이건 경계 ①에서 우리 자신이 저지른 "형식은 통과하고 검증은
안 된" 주장이다. 표에 숫자가 있으면 측정된 것처럼 보인다. §11.0이 이후 모든 측정에
조건 동봉을 강제하는 이유다.

### 🔴 2026-08-16 — 도달불가 가중치 `1.58 GB / 21.84%`

**철회.** `paligemma.lm_head.weight`(1.05 GB)를 죽은 것으로 셌으나 그것은
`embed_tokens.weight`와 tied된 **토큰 임베딩 테이블**이다. 이름 단위 감사가 만든 오탐이다.
정정 수치는 `526,647,296 B / 7.28%`, 텐서 하나(§4.11a).

### 🔴 2026-08-16 — 지연 차이가 "sd 안"이라는 진술

**철회.** 개별 호출 sd와 *평균의* 차이를 비교한 잘못된 통계였다. n=500에서 t = 6.1로
분해된다. 정정 진술은 §4.7.


작업 중 세웠다가 측정으로 무너진 것들. **논문에 남으면 안 된다.**

| 주장 | 실제 |
|---|---|
| "attn_vec 병합은 수학적으로 등가다" | 틀렸다. 그것이 원인이었다 |
| "PyTorch의 Gemma 산술이 JAX와 다르다" | 참조 구현이 expert LoRA를 통째로 빠뜨렸다 |
| "attn_vec은 접을 수 없다" | 올바른 규칙으로 정확히 접힌다 (1.9e-15) |
| "v2가 단조 개선(0.72 → 1.32 → 1.49%)" | probe set이 달랐다. 분모가 6.085° → 6.463°로 이동 |
| "`@dynamic_rope_update`가 매 forward 복구한다" | rope_type "default"에는 디스패치 안 됨 |
| "j6 29% → 99%는 손목 회전이 죽었다는 뜻" | teleop `\|dj6\|` 중앙값 0.069°/frame. 방향은 고정. 측정된 j6은 스크립트 모션의 IK 부산물 |
| "`sum_N(B)` 병합식이 우리 기여" | #958에 이미 있다 |
| "grasp 순간 AUC 0.80 = 이벤트를 읽는다" | sham 없는 검정. 팔이 움직이므로 아무 지점에서나 0.80 |
| "teacher-forced split이 리드인 가설을 기각했다" | 두 band 요구량 분포가 안 겹쳐 ratio 비교 해석 불가. 실기가 오히려 가설을 지지 |
| "byte-identical" | attn_vec만 동일. 나머지는 1 ULP 차이 존재 |
| "foldable = not orphan" | `attn_vec`은 foldable이다. `standard_merge_safe`가 맞다 |
| "`e7_bundle_v1_fixed`는 제3의 fold 상태 → rollout에서 배제" | **runtime 번들이다**(884 텐서, `o_lora` 그래프 내 유지). 정책 출력에서 derived와 rel 0.0025로 등가 → corrected 군. §4.9 |
| "`_fixed` vs ordinary 0.0184 = 둘 다 아님" | `_fixed`가 base(미병합)여서 나온 `\|dW_ord\|/\|W\|` 그 자체였다 |
| "manifest가 번들을 식별한다" | `v1`과 `_fixed`의 manifest가 byte 동일. 텐서 개수 또는 sha256으로만 구별된다 |

## 젯슨/사용자가 정정해 준 것

- upstream 프레이밍은 좁게: #989는 이것일 수 없고 #810은 closed·무관
- "18 blocks × 2 gated residual updates = 36 residual updates"이지 "36 layers"가 아니다
- `action_out_proj` 노름비 설명은 가능하나 미증명 (비등방 사상은 같은 노름 다른 방향
  입력에서 출력 노름을 바꿀 수 있다)
- 지연시간 2095 ms(websocket) vs 3001 ms(in-process) 비교는 무효. 같은 경로로는 +251 ms (+9%)
- state는 `/xarm/joint_states` 구독 = 컨트롤러 피드백(측정값). 실행/명령 비 0.97~1.00
- A3 위반 시 raise는 정리의 결과가 아니라 구현의 fail-closed 동작
- 실험 규모 숫자는 두 테스트가 다르다: 2,160(property)과 2,700(topology)

---

# 11. 논문 4줄

## 11.0 축 결정 (2026-08-16) — einsum 논문이 아니라 **배포 계약 논문**

`§3`만 있으면 "einsum 논문"이고, 경계 계약이 앞에 서면 **"엣지 VLA 배포 계약 논문"**이다.
후자로 간다. 이유는 일반화 스케일이 아니라 **증거의 형태**다 — 우리가 겪은 실패 다섯 개가
서로 다른 버그가 아니라 **같은 형태**이기 때문이다:

| # | 층 | 실패 | 누가 만들었나 | 증거 |
|---|---|---|---|---|
| 1 | 연산자 | ordinary fold가 head축을 무시 | 우리 코드 | §4.1–4.3 |
| 2 | 번들 metadata | `pytorch_lora_merged`가 미병합 번들에 | 우리 코드 | §4.9 |
| 3 | 배포 이력 | 롤아웃 기록에 번들 ID 없음 | 우리 코드 | §4.10 |
| 4 | 변환기 이력 | 08-14 gate8이 옛 변환기 산출물 | 우리 코드 | §4.10 |
| 5 | **가중치 구성** | **526MB(7.28%)가 forward에 도달하지 않는데 매 변환 새 난수로 출하됨** | **stock 생성자 기본값** | **§4.11·4.11a** |

**공통 형태: 형식은 통과하고 의미는 틀린다.** 각 단계의 주장이 다음 단계에서 검증되지 않는다.

5번이 논증의 무게중심이다. 1–4는 "당신들 파이프라인이 허술했던 것 아니냐"는 반문이
성립하지만, 5번은 아무도 실수하지 않았는데 발생한다 — `GemmaForCausalLM`을 config로
인스턴스화하면 당연히 그렇게 된다. **계약이 필요한 이유가 개별 실수가 아니라 생태계
기본값이라는 증거다.**

### 5경계 계약

```
학습 ───▶ 변환 ───▶ 번들 ───▶ 기동 ───▶ 실행
      ①수치      ②구성      ③내용      ④해시      ⑤기록
```

| 경계 | 무엇을 강제하는가 | 검사 | 위반 시 | 상태 |
|---|---|---|---|---|
| ① 수치 parity | 변환본이 원본 런타임과 같은 값을 내는가 | JAX 런타임 대비 rel/cos, fold 규칙 유도 | 번들 생성 중단 | 🟢 §4 |
| ② 구성 감사 | **출하 텐서가 forward에 도달하는가** | 실서빙 forward 1회 + module hook, storage(`data_ptr`) 단위 귀속 | 경고 + 크기 보고 (`--fail-on-unreached`로 차단) | 🟢 §4.11a **526MB / 7.28% 적발** |
| ③ 내용 스탬프 | 번들이 주장하는 상태가 내용에서 유도되는가 | `inspect_weights`, `weights_sha256`, `source_params_sha256` | export 거부 | 🟢 §4.10·4.11c |
| ④ 기동 게이트 | 로드된 것이 의도한 산출물인가 | 기동 시 해시 대조 | 서빙 거부 | 🟡 젯슨측 |
| ⑤ 실행 기록 | 이 롤아웃이 무엇으로 돌았는지 사후 확인 가능한가 | 롤아웃 로그에 번들 해시 | — | 🔴 미구현 |

**이 계약은 einsum-LoRA와 무관하게 일반적이다.** ONNX·TensorRT·양자화 어디서든 "변환이
의미를 보존했는가"를 강제하는 구조는 같다. orphan axes는 경계 ①을 채운 **하나의
인스턴스**다.

### 본문 구조

```
§1  문제: 엣지 VLA 배포에서 변환은 형식을 통과하고 의미를 틀린다
§2  계약: 5경계와 각 경계에서 검증되어야 하는 것
§3  인스턴스 1 — 연산자 의미: orphan axes, Proposition 1        [경계 ①]
§4  인스턴스 2 — 출하 구성: 도달불가 텐서 526MB                  [경계 ②]
§5  인스턴스 3 — provenance: 선언이 아니라 내용에 묶기            [경계 ③④⑤]
§6  강제: fail-closed gate (변환 시점) + 기동 게이트 (온디바이스)
§7  검증: 4,860 case + 외부 6 lowering
§8  정책 수준 효과 (flow 적분 증폭)
§9  온디바이스 비용 (RTX / Jetson)
§10 실기 관측 (n=2, 정성)
```

### 🔴 골격이 각 측정에 강제하는 것

경계별로 무엇을 기록해야 하는지가 **먼저** 정해져야 한다. §8.2가 run5 하나였고 §4.3
(1-step/10-step)에 관측 수 표기가 아예 없는 것이 골격 없이 잰 결과다. 앞으로 모든
측정은 다음을 함께 적는다:

```
경계 · 하드웨어 태그([R]/[J]/[P]) · n · 표본 단위(프레임/입력/draw)
시드 · warm-up · 산출 스크립트 경로 · 커밋 해시
비교 기준(reference)과 그 기준이 이동하지 않았다는 근거
```

### 기준(reference)이 이동하지 않았다는 근거 `[R]`

parity 기준은 JAX 런타임이다. 학습(`08-12 10:42`, 커밋 `eb60745` 시점) 이후 HEAD까지
`src/openpi/models/` 전량을 대조했다:

| 파일 | 삭제된 줄 | 판정 |
|---|---|---|
| `lora.py` | `_make_lora_eqns` 본문 17줄 | 모듈 레벨 `make_lora_eqns`로 **문자 그대로** 이동. 문자열 대수 동일 |
| `pi0.py` | 1줄 (`compute_loss` 반환) | task-metric 항 추가. **`sample_actions` 무손상** |
| `pi0_config.py` | 0줄 | 순수 추가 |

parity는 추론 경로에서 재므로 **기준은 이동하지 않았다.**

## Abstract에 들어갈 문장 (headline)

> **공개 JAX einsum-LoRA 생태계에 weight fold 참조 구현이 존재하지 않는다.** 접기를
> 시도하지 않은 구현들은 문제를 회피했고, 실제로 시도한 유일한 공개 구현은 무너졌다.
> 그리고 안전한 쪽조차 **어디에도 명시되지 않고 테스트되지도 않는 불변식** — up-projection에
> 수축 label이 남지 않는다 — 에 기대고 있다. 우리는 그 불변식을 식에서 판정 가능한 조건으로
> 적고, 강제하고, 위반이 실제 로봇 거동으로 전파되는 경로를 정량화한다.

**이건 버그 리포트가 아니라 관행이 모르고 기대고 있는 조건의 발굴이다.** LoRA 문헌은
어댑터가 *언제* 접히는지 답하지만(추론 시점 선형성), *어떻게* 접히는지는 행렬 경우에만
정착되어 있다 (§D1.1).

**분모 주의.** "`O ≠ ∅`는 openpi 하나뿐"을 약점으로 쓰지 말 것. **fold를 실제로 시도한
공개 구현이 하나뿐이었고 그 하나가 무너졌다** — 모수 1, 실패 1이다.


**C1 Problem.** Tensor-structured einsum LoRA의 cross-framework 배포에서 통상적인
matrix-style folding이 학습된 operator semantics를 보존하지 않을 수 있다. 선형성은 등가
weight의 **존재**를 보장하지만 **구성**을 주지 않으며, 생태계가 쓰는 유일한 구성
(`W + BA`)은 수축 축이 하나일 때만 옳다. 실패는 조용하다 —
키·shape·dtype이 동일해 strict 로딩이 통과하고, 증상은 "학습 부족"과 구분되지 않는다.

> **Introduction 순서 (반드시)** — 문제 class에서 시작한다. 사건에서 시작하지 않는다.
>
> 1. **class**: LoRA를 einsum 연산자에 붙이면 어댑터는 2단 수축으로 내려간다. 이 lowering은
>    프로젝트마다 다르고 (§4.8: 3개 프로젝트가 서로 다르게 내린다), weight 하나로 접는
>    연산은 lowering에 의존한다. 행렬 유추(`W + A@B`)는 lowering이 아니라 층을 보고 있다.
> 2. **gap**: 공개 einsum-LoRA 라이브러리 중 이 fold의 정답을 제공하는 것이 없다 —
>    gemma의 `fuse_params()`는 `NotImplementedError`, lorax는 거부, keras·peft는 class를
>    회피. 그래서 fold가 필요한 사람은 각자 유추로 쓴다.
> 3. **why it is hard to catch**: 키·shape·dtype이 전부 일치하므로 로딩·정적검사·타입
>    검사 어디도 걸리지 않는다. 관측 가능한 지점은 값뿐이다.
> 4. **evidence, 여기서 처음 사건이 등장한다**: 그 유추를 우리 배포 경로가 10주간 실행했고,
>    한 연산자에서 fold가 norm의 28.2%만 보존했으며, flow 10-step 적분에서 1.602로
>    누적됐고, 실기에서 관절 봉투 1.2% 안·파지점 547.6 mm로 나타났다.
> 5. **contribution**: 조건(Proposition 1) → 이름 없는 lowering → fail-closed 게이트 →
>    외부 lowering으로 검증.
>
> 사건은 **동기가 아니라 증거의 위치**다. 1–3이 없으면 이 논문은 버그 리포트가 된다.

**C2 Theory.** einsum index 구조에 기반해 adapter update의 exact foldability 조건(A3)과
올바른 weight lowering을 정식화한다 (Proposition 1). `O = ∅`인 경우가 통상 규칙으로
환원된다 (Corollary 1).

**C3 System.** operator 이름에 의존하지 않는 equation-driven lowering과, runtime parity가
보장되지 않으면 번들 생성을 중단하는 fail-closed verification, 그리고 배포측이 값으로
확인하는 manifest provenance.

**C4 Evaluation.** synthetic operator family(15 topology / 2,700 cases) → **외부 3개
프로젝트가 이미 배포한 6 lowering(불일치 0, out-of-sample)** → 실제 VLA action
expert(2,160 configurations) → multi-step flow integration(E6/E7 두 embodiment) → paired
deployment behavior(bundle-only, bootstrap CI) → 실제 로봇(관절 봉투 1.2%→100%, 파지점
547.6→3.6 mm). 두 하드웨어에서 **런타임 어댑터 대비 추가 비용 없이**(RTX −7.2%, Jetson
−4.9%) reference semantics를 복원한다.

> Public einsum-LoRA implementations rely on an invariant none of them states: that the
> up-projection carries no contracted label. We name it, derive the fold that holds without
> it, enforce it with a fail-closed parity gate, and quantify how violating it propagates
> from operator error to physical robot behavior.
>
> *(이전 판: "From a known OpenPI-specific merge exception, we derive..." — 사건에서
> 시작하는 문장이라 폐기. 사건은 §evidence에 둔다.)*

## Scope (본문에 명시할 것)

1. **일반 einsum에 대한 정리가 아니다.** repeated index, diagonal, broadcasting은 A1이
   배제한다. openpi가 생성하는 Einsum-LoRA family에 대한 구조적 guard다.
2. **게이트는 서술이 틀린 경우를 잡지 않는다.** 식이 서술하는 2단 수축에 대해 fold를
   검증할 뿐이다.
3. **`O ≠ ∅` ⇒ 항상 실패는 아니다.** "not structurally guaranteed to preserve semantics".
4. **LoRA를 쓰지 않는 경로의 JAX/PyTorch 차이는 열려 있다.** 이 작업은 LoRA로 적응된
   정책을 배포하는 한 경로를 닫은 것이다.
5. **⑥-B 독립 재현 미완.** 현재 실기 증거는 단일 discovery checkpoint에서 나왔다.
6. **외부 대조는 6개 lowering이다.** §4.8은 술어가 외부 설계를 정확히 분류한다는 것을
   보이지만, 공개 einsum-LoRA 구현 자체가 적다. 표를 채우려고 무관한 항목을 넣지 않았다.
7. **결함이 널리 퍼져 있다고 주장하지 않는다.** 오히려 반대다 — 조사한 공개 구현 중
   `O ≠ ∅`가 되는 형태로 내린 것은 openpi뿐이다. 142개 저장소 수치는 vendoring 노출량이지
   독립 발생 수가 아니다.

# 12. 남은 작업 (2026-08-16)

| 항목 | 상태 | 다음 행동 |
|---|---|---|
| #1 외부 방정식 앵커링 | ✅ | §4.8, `lora_fold_external_test.py` |
| #2 §6 매핑 / #3 baseline 외부 행 / #4 사전성 / #7 Intro 순서 | ✅ | C4 머리말, §4.8 Table 2, 4.1 각주, §11 |
| **D1 related work** | 🟡 **초안 완료** | `○` 표시 항목 원문 확인. **D1.1의 부정 주장이 최우선** |
| bundle hash 재분류 | 🟢 **학습서버 몫 완료** | §4.9. 번들 3종 확정 + sha256 + 정책 출력 등가성. **남은 것은 젯슨의 run→해시 매핑뿐** |
| 변환기 manifest 3-상태화 | ✅ | `inspect_weights`가 내용에서 유도. `weights_sha256`·`tensor_count`·`attn_vec_merge_provenance` (§4.10) |
| **경계 ② 도달성 감사** | ✅ **신규** | `audit_reachable.py`. 세 번들 공통 **526 MB / 7.28% 미도달**. tied weight 오탐 1건 자체 정정 (§4.11a) |
| **경계 ③ 계보 상단 결속** | ✅ **신규** | `hash_params_tree()` → manifest `source_params_sha256`. E7 `11addc9c…` (§4.11d) |
| **§4.3 flow 증폭 재측정** | ✅ **신규** | `measure_flow_amplification.py` — 조건 JSON 동반. 구 수치는 산출 조건 미기록이라 대체 |
| **§4.7 지연 통계 정정** | ✅ **신규** | sd 표에 추가. "sd 안"은 틀린 통계 → t=6.1로 분해되나 순서 교락 (§4.7) |
| **경계 ⑤ 실행 기록** | 🔲 | 롤아웃 로그에 `weights_sha256` 기입 — **젯슨 몫**. 이게 없어서 run→번들 매핑이 사후 추론이 됐다 |
| derived 4.9% vs runtime 0.0% | 🟡 **fold 원인 배제(추론)** | §4.9: 정책 출력 차이 chunk당 **0.0070°**(결함 4.5767°의 1/654, 성분은 bf16 저장 §3.4). 이 크기로 4.9%p를 만들 수 없다. ⚠️ **이건 크기 논증이지 측정이 아니다.** derived 30회의 **envelope-out 산포**를 받아 4.9%p를 덮는지 보면 데이터로 닫힌다 — 젯슨 질의에 포함됨 |
| Jetson trial-level | 🔲 | 10·10·30 per-run 값 대기 |
| ⑥-B 독립 재현 | 🔲 | 새 카메라 배치 + 수집 대기 |

## 라벨 규약 (2026-08-16 확정) — 글자를 버리고 이름을 쓴다

학습서버의 `A/B/C`(runtime/naive/derived)와 젯슨의 `B=runtime`이 충돌했다. 글자는 어느
쪽으로 통일해도 다른 쪽 기록을 소급해 다시 읽어야 하므로, **글자를 폐기**한다. 이후 모든
문서·스크립트·회신은 세 팔을 다음 이름으로만 부른다:

| 이름 | 번들 | `attn_vec` 표현 | 텐서 수 | `weights_sha256[:16]` |
|---|---|---|---|---|
| **runtime** | `e7_bundle_v1_fixed` | 어댑터가 그래프에 남음 (미병합 base W) | 884 | `9ce49845d2ac41ce` |
| **ordinary** | `e7_bundle_v1` | `W + A@B` — 결함 fold | 848 | `481038b50e0eb4fe` |
| **derived** | `e7_bundle_v1_merged` | `W + A@(Σ_N B)` — 식에서 유도 | 848 | `f648be200b6ca8f1` |

⚠️ **디렉터리 이름으로 부르지 말 것.** `_fixed`가 runtime이고 `_merged`가 derived인데
이름은 그렇게 말하지 않는다 — 이것이 §4.10이 지목한 실패 그 자체다. 애매하면 해시로 부른다.

`naive`는 §4.2/Table 2의 **baseline 이름**(`_naive`)과 충돌하므로 번들 이름으로 쓰지 않는다.
