# JAX→PyTorch 배포 충실도 — 작업 기록

2026-08-13 ~ 08-15 · 학습서버 (NVIDIA RTX A5000, 24564 MiB, driver 550.163.01)

이 문서는 무엇을 했고, 무엇이 측정으로 뒷받침되고, 무엇이 아직 아닌지를 구분해서 적는다.
수식과 증명은 `docs/LORA_FOLD_PROPOSITION.md`에 있고 여기서는 반복하지 않는다.

---

## 0. 한 문단 요약

E7(xArm6) 정책이 실기에서 이상한 궤적을 보였다. 원인은 학습도 데이터도 아니고
**JAX 체크포인트를 PyTorch로 변환할 때 어댑터 하나를 잘못 접은 것**이었다. 어댑터는
누락되지 않았다 — 키도 shape도 dtype도 정상이라 strict 로딩이 통과하고, 추론이 에러 없이
돌고, 그럴듯한 숫자가 나온다. 틀린 것은 값뿐이다. 수정은 그 연산자의 einsum이 실제로
무엇을 수축하는지 읽는 것이고, 그 결과 규칙을 **연산자 이름 없이 식에서 유도**할 수
있게 됐다. 잘못된 변환은 이제 번들 생성 단계에서 거부된다.

---

## 1. 결함

### 1.1 위치

액션 전문가(`gemma_300m_lora_r16`, width 1024, heads 8, head_dim 256, rank 16)의
**출력 투영** `attn_vec_einsum_1`. `src/openpi/models/gemma.py:260`.

openpi는 LoRA 식을 손으로 쓰지 않는다. `lora.Einsum`이 base einsum 문자열을 치환해서
두 개의 LoRA einsum을 자동 생성한다 (`lora.py:_make_lora_eqns`). 문자열 치환일 뿐이라,
결과 식이 성립하는지 검사하지 않는다.

```
q_einsum        BTD,NDH->BTNH     →  eqn_b  BTNL,NLH->BTNH     N 이 양쪽에 있음   배치축
attn_vec        BTNH,NHD->BTD     →  eqn_b  BTL,NLD->BTD       N 이 우변에만      순수 합산
```

`attn_vec`의 `eqn_b`에서 `N`은 좌변(`BTL`)에도 출력(`BTD`)에도 없다. einsum은 그런 라벨을
**합산해버린다.** 즉 8개 헤드의 `B`가 하나로 합쳐져 모든 헤드가 같은 rank 벡터를 읽는다.
헤드가 결합돼 있다.

`axes=(-2,-1)`은 4개 어댑터가 공유하는 기본값이고, `q/kv`에서는 `(D,H)` = (입력축, 출력축)을
집어 `N`이 배치로 남는다. `attn_vec`은 weight shape가 `(N,H,D)`라 같은 `axes`가 `(H,D)`를
집고, **base einsum이 수축하는 축인 `N`이 고아가 된다.**

### 1.2 무엇이 틀렸나

기존 변환기는 보편 규칙 `W + A@B`를 적용했다. 그러면 헤드 `n`이 자기 `B`하고만 짝지어지고
나머지 7개 항이 사라진다.

```
기존   dW[n,h,d] = Σ_l a[n,h,l] · b[n,l,d]
정상   dW[n,h,d] = Σ_l a[n,h,l] · ( Σ_n' b[n',l,d] )
```

### 1.3 정량

어댑터 4종의 병합 등가성 (런타임 대비 상대오차):

| 어댑터 | 오차 |
|---|---|
| `q_einsum_1` | 1.35e-15 |
| `kv_einsum_1` | 1.35e-15 |
| `mlp_1/gating_einsum` | 1.33e-15 |
| `mlp_1/linear` | 2.71e-15 |
| **`attn_vec_einsum_1`** | **5.77e-02** |

layer 0에서 어댑터가 출력을 0.059만큼 움직이는데 기존 fold는 0.016만 재현했다 — **27%.**
노름 비율로 1/√8 ≈ 35%가 기대값이고, 부호 상쇄를 감안하면 맞아떨어진다.

E7 체크포인트 실측:

```
derived vs 기존 A@B   rel 0.9108
기존 규칙이 보존한 노름   28.2%
|dW|/|W|              정상 0.0688  vs  기존 0.0162
```

### 1.4 왜 액션이 무너졌나

누락된 73%가 **18개 블록 전체**의 attention 출력을 오염시키고, flow matching의 10 Euler
step이 매번 이미 틀린 상태에서 출발하면서 증폭된다. 결과는 학습 진폭의 약 1/3, 샘플링
노이즈 2배.

---

## 2. 수정

### 2.1 규칙

```
O   = L(b_rhs) \ ( L(a_out) ∪ L(out) )                     orphan axes
dW  = einsum( a_rhs , b_rhs∖O -> rhs ;  A , Σ_O B )
```

`O = ∅`이면 이 식이 정확히 `W + A@B`로 환원된다. **하나의 식이 두 경우를 모두 덮는다.**

### 2.2 Proposition 1

`docs/LORA_FOLD_PROPOSITION.md`에 statement, 증명, corollary, 예제.

가정은 셋:

- **A1** 평범한 Einstein summation (피연산자당 라벨 1회, ellipsis 없음, diagonal 없음)
- **A2** rank 라벨 `L`이 base 식에 없음 (`make_lora_eqns`가 강제)
- **A3** `β ∈ L(out)` — **유일한 *추가* 구조 조건**

A3는 rank 축이 첫 수축에서 살아남는 조건이다. 위반하면 `eqn_a`가 rank를 즉시 합산해버려
접을 병목 자체가 없다.

**필요 없는 것도 적어뒀다**: `α`가 수축될 필요는 없다. `BTD,NDH->BTNH` with `axes=(0,2)`는
`α = N`이 출력에도 있는데 정확히 접힌다 (9.5e-08). "두 라벨은 수축축 하나 + 출력축 하나"라는
자연스러운 추측은 증명이 요구하는 것보다 강하다.

### 2.3 코드에서 사라진 것

변환기에 **`attn_vec`라는 문자열이 없다.** 병합 루프가 6개 어댑터를 동일하게 처리하고
규칙은 식에서 나온다. "특수 케이스 등록" 단계가 필요 없었다.

---

## 3. 검증

### 3.1 수정 전후 (E6/E7 두 embodiment)

```
                 before   runtime adapter   corrected fold   nratio   cos
E7 · 1 step       0.276        0.019            0.018        1.005   0.99987
E7 · 10 step      1.602        0.009            0.009        1.003   0.99995
E6 · 1 step       1.144        0.032            0.037        0.997   0.99922
E6 · 10 step      2.010        0.027            0.023        0.993   0.99950
```

10 step이 1 step보다 낮아졌다 — **적분이 발산하던 자리에서 수렴한다.**

E6는 대조군이다. 수정 전 E7보다 더 나빴고, 이는 3카메라 스테이지 특유의 문제가 아니라
변환 결함임을 말한다. 한 번의 수정이 둘 다 닫았다.

### 3.2 property test — `examples/lora_fold_property_test.py`

openpi 실제 어댑터 6개 × rank(1,2,4,16,32) × heads(1,2,8) × dim 3종 × alpha 4종(`α≠r` 포함)
× dtype 2종 = **2160 configurations, 최대 상대오차 5.8e-07, 실패 0.**

### 3.3 topology test — `examples/lora_fold_topology_test.py`

**15 equation topologies, 4개의 서로 다른 orphan set, 그중 9개는 openpi에 존재하지 않는 식.**
rank 4종 × size 3종 × alpha 3종 × seed 5종 = **2700 cases, 최대 9.9e-07, 실패 0.**

| `O` | 식 | cases | 최대 rel |
|---|---|---|---|
| `∅` | `BTD,NDH->BTNH` `BSD,2KDH->2BSKH` `BSD,3KDH->3BSKH` `BTF,FD->BTD` `BTD,GDF->GBTF` `BTD,GKDF->GKBTF` `BTD,DNH->BTNH` | 1260 | 1.7e-07 |
| `{N}` | `BTNH,NHD->BTD` `BTD,NDH->BTH` `BTNH,HND->BTD` `BTND,NDH->BTH` | 720 | 3.5e-07 |
| `{K}` | `BTKD,KDH->BTH` `BSKD,KDH->BSH` | 360 | 3.3e-07 |
| `{N,K}` | `BTNKH,NKHD->BTD` `BTNKD,NKDH->BTH` | 360 | 9.9e-07 |

**대조군이 더 중요하다.** 일반 규칙은 술어가 safe라고 한 7개에서 정확(≈9e-08)하고, 아니라고
한 8개에서 ≈1.0으로 틀린다. **15개 topology 전부에서 술어가 측정과 일치한다.**

⚠️ 이는 criterion의 유용성에 대한 증거이지, `O ≠ ∅`면 항상 깨진다는 정리가 아니다. 특정
`A, B`가 우연히 일치할 수 있다.

### 3.4 증명–코드 일치 — `examples/lora_fold_proposition_test.py`

같은 15개 식에서 문서의 주장을 코드와 대조: `L ∉ O`, `α,β ∉ O`, A3 ↔ rank 생존,
`L(dW) = L(rhs)`. **위반 0.** 리스트를 topology test에서 import하므로 두 파일이 서로 다른
커버리지를 보고할 수 없다.

### 3.5 회귀 — 배포된 번들과 대조

```
attn_vec              완전 동일
나머지 4개             100만개 중 1개가 bfloat16 1 ULP
                      (einsum 과 matmul 의 float32 누적 순서 차이)
```

⚠️ 표현 주의: **byte-identical이 아니다.** "numerically equivalent up to bfloat16 rounding"이
정확하다.

---

## 4. Table 1 — 대안 대비

`examples/lora_fold_baselines_test.py`, 15개 연산자 각 1개 대표.

| | exact | 조용히 틀림 | 규칙 없음 | 적용 불가 |
|---|---:|---:|---:|---:|
| `W + A@B` | 6 | **7** | 0 | 2 |
| flatten · matmul · reshape | 6 | **6** | 3 | 0 |
| manual, 이름 dispatch (#960) | 6 | 0 | **9** | 0 |
| 같은 규칙, 위치 기반 | 5 | **2** | 6 | 2 |
| equation-derived (본 작업) | **15** | 0 | 0 | 0 |

마지막 줄보다 중요한 두 가지:

**선행 규칙은 틀리지 않는다.** 이름으로 dispatch하면 openpi의 6개에서 전부 정확하고,
나머지 9개에 대해 할 말이 없을 뿐이다. 차이는 정확도가 아니라 **커버리지**다. 확장하려면
사람이 식을 읽고 분기를 추가해야 하고, **그게 실패한 지점이다** — 빠진 분기가 출력 투영이었고
우리 변환기는 10주간 그 분기 없이 돌았다.

**식 없이 일반화하면 틀린다.** head-sum을 이름 대신 위치로 적용하면 — 식을 안 읽고 기계적으로
확장할 수 있는 유일한 방법 — 일반 규칙이 이미 처리하던 `BTD,NDH->BTNH`를 rel 1.7로 망가뜨린다.

```
BTD,NDH->BTNH    N 이 out 에 있음   →  배치   →  합산하면 안 됨
BTNH,NHD->BTD    N 이 out 에 없음   →  수축   →  합산해야 함
```

두 식의 `N`은 **같은 위치, 같은 shape.** 위치만으로는 구별 불가능하다. 그 구별은 식에만 있다.

---

## 5. fail-closed 게이트

### 5.1 왜 필요한가

올바른 번들과 결함 번들은 **키가 같다.** strict 로딩이 막지 못한다. 검사는 두 형태가 아직
같이 있는 변환 시점에만 가능하다.

`assert_merge_parity`가 병합 **전에** 실행돼서, 어댑터마다 layer마다 같은 랜덤 활성을
런타임 형태와 병합 weight에 통과시키고 1e-5를 넘으면 변환을 중단한다.

```
기존 규칙으로 attn_vec   rel 0.9108      (허용치 1e-5 의 9만배)
현재 규칙                최대 1.5e-06
```

어댑터가 하나도 없는 체크포인트도 거부한다 — 그게 upstream #958이 보고한 실패다.

### 5.2 실증

조건 B(결함 번들)를 의도적으로 재생성하는 데 필요했던 것:

```
① fold_delta 를 np.matmul 로 교체        1줄
② assert_merge_parity 우회               1줄   ← 이게 없으면 변환이 중단됨
```

**①만으로는 번들이 안 나온다.** 결함 번들을 만들려면 게이트를 의도적으로 꺼야 했다.

### 5.3 게이트의 한계 (논문에 scope로 명시할 것)

게이트는 **식이 서술하는 2단 수축**에 대해 fold를 검증한다. 런타임이 그게 아니면
(예: 두 단계 사이 비선형) 등가 weight가 존재하지 않고, 모든 folding 규칙이 뭔가를 반환하며,
게이트는 통과시킨다. **올바르게 서술된 어댑터의 잘못된 fold를 잡지, 서술 자체가 틀린 경우를
잡지 않는다.**

번들에는 `manifest.json`의 `"attn_vec_merge": "head_summed"`가 들어가고, 배포측
`REQUIRED_MANIFEST_VALUES`에서 부재/불일치 시 기동 거부하도록 했다.

---

## 6. Gate ⑧-A — 추론 비용 (RTX A5000)

세 조건, 한 프레임워크(PyTorch 2.7.1+cu126), 한 프로세스, 한 GPU.

```
동일   bfloat16 저장 · 동일 JAX 체크포인트(19999) · 동일 policy entry point
       동일 관측 1프레임 · noise seed 20260814 고정 · batch 1 · horizon 16
       warm-up 100 · 측정 500 · 타이머 앞뒤 torch.cuda.synchronize
       compile 세 조건 모두 비활성
다른 것  attn_vec 어댑터의 표현 방식. 그것뿐
```

| | mean | p50 | p95 | p99 | sd | peak | correct |
|---|---:|---:|---:|---:|---:|---:|---|
| A runtime | 176.67 | 176.28 | 180.90 | 182.35 | 2.14 | 7.12 GiB | 기준 |
| B naive | 163.22 | 162.85 | 166.50 | 169.15 | 1.67 | 7.11 GiB | cos 0.72172 ✗ |
| C derived | 163.95 | 163.54 | 167.87 | 170.06 | 2.10 | 7.11 GiB | cos 1.00000 ✓ |

정확성(A 기준, 같은 실행에서 측정):

```
                rel      cos     norm ratio   max |Δ| deg
B naive      0.7751  0.72172       1.0706        1.0742
C derived    0.0022  1.00000       0.9990        0.0042
```

**B는 진폭 감소가 아니라 방향 붕괴다.** 노름은 오히려 7% 크고 cos가 0.72다.

```
C − B  =  +0.73 ms (+0.45%), peak +0.000 GiB     ← sd 1.7~2.1 ms 안
A → C  =  -12.71 ms (-7.2%)
```

**주장**: "더 빠른 folding"이 아니라 — *static folding의 inference-cost advantage를 유지하면서
tensorized adapter의 source semantics를 보존한다.* 정확성이 공짜다.

⚠️ 하드웨어는 **RTX A5000**이다. 이전 기록의 "RTX 5000 Ada"는 오기.

---

## 7. 실기 결과 (Jetson AGX Orin + xArm6)

수정 전후 파지점 거리:

```
결함 번들      357.1 mm / 547.6 mm
run14          54.5 mm
run19          128.1 mm   ← 최초의 그리퍼 close (1.000), approach → grasp → lift 전이
```

이전 세션의 bundle-only paired n=50 (동일 config/tasks/norm_stats/848 tensor key·shape/
stock code/seed 20260814):

```
sample noise        4.90° → 2.45°
cosine              0.756 → 0.947
sign agreement      0.670 → 0.763
bias                6.15° → 4.87°
insert phase cos    0.359 → 0.955
step 1/5/10/16      전부 개선
```

⚠️ 이 n=50 수치는 **이전 세션에서 산출됐고 이 세션에서 재현하지 않았다.** 논문에 넣기 전에
산출 스크립트와 로그를 확정할 것.

---

## 8. 남은 파지 실패 — 진단

수정 후에도 파지가 안정적이지 않다. **변환과 별개의 두 문제**를 측정했다.

### 8.1 그리퍼를 보는 카메라가 없다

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

```
                      AUC frames  AUC diffs  peak lag  across/before
gripper close         0.803/0.757  0.770/0.787  -10, -8    0.94, 0.90
sham (같은 approach)   0.772/0.738  0.826/0.796  -10, -10   0.21, 0.26
sham (carry)          0.498/0.555  0.449/0.507   -2, +2    1.03, 0.98
lift (positive ctrl)  0.775/0.731  0.911/0.903  +10, +9    1.44, 1.41
```

- sham(carry)이 우연 수준(0.449/0.507) → **검정 자체는 작동한다**
- gripper close는 **같은 운동 영역의 sham보다 낮다** → 기여 0
- lift는 positive control로 통과 → **특징이 약해서 못 잡은 게 아니다**

`label_image`는 책장 라벨 고정 카메라로 프레임간 변화가 1.235 상수, 파지와 무관하다.

논문 문장:

> The grasp transition was measured to be unobservable in the collected views before the
> change. Against a sham event drawn from the same motion regime, the gripper close adds
> no separability (AUC 0.770/0.787 vs sham 0.826/0.796) and produces no peak in image
> change (0.94×, 0.90×), while the lift — the positive control on the same frames and
> features — separates at 0.911/0.903 with a peak at +9 frames and 1.4× the change.

⚠️ 제 첫 AUC 검정은 sham 없이 돌려서 무효였다. 팔이 계속 움직이므로 20프레임 떨어진 두 창은
무엇을 기준으로 잡든 갈린다.

### 8.2 스크립트 리드인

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
학습 실패가 아니라 요구가 불가능하다.

```
0..56 제외 시   6,552 프레임 = 코퍼스 11.0%, approach 의 57%
```

정지 8프레임(56..64)은 남겨야 한다. 추론에서 스크립트 이동이 끝나면 팔이 정확히 그 상태로
멈춰 있고, 그게 정책의 첫 관측이어야 한다.

**삽입 구간은 스크립트가 아니다.** `carry` rel 1.07~1.71, `insert` rel 0.71~2.02 — 전부
사람 조작. `LEARNABLE_SOURCES`에 `waypoint_route`를 남긴 근거로 든 "버튼 누르면 플래너가 간다"는
이 코퍼스에서 일어나지 않았다. 즉 **"넣는 것"은 원래 배울 수 있는 데이터다.**

### 8.3 teacher-forced split — 결론 안 남

리드인 가설을 로봇 없이 검증하려 했으나 **band 간 비교가 성립하지 않았다.**

```
요구량 분포   scripted median 17.29 deg/joint
             operator median  2.63,  p90 5.15
             → 겹치는 구간 없음
```

ratio는 요구량의 함수다 (작을수록 1을 넘음):

```
group               ask   ratio   |err|  noise  err/noise  sign ok
scripted          14.71   0.941   1.10   0.29      3.8      98.1%
operator all       3.18   0.879   1.92   0.90      2.1      82.1%
operator matched   5.08   0.651   2.78   0.98      2.9      83.5%
operator small     1.50   1.412   1.45   0.78      1.8      77.3%
```

**살아남는 비교는 부호 일치율뿐이다** — 노이즈는 진폭을 줄이지 방향을 뒤집지 않고,
`err/noise`가 1.8~2.9라 오차가 샘플링만은 아니다.

```
scripted   98.1%      50번에 1번
operator   82~84%     5번에 1번 관절이 반대 방향
```

**리드인 가설은 기각도 지지도 안 됐다.** 다만 방향 오류가 몰린 구간이 그리퍼가 안 보이는
구간과 일치한다.

### 8.4 부수 — phase 라벨은 정상

```
close - label[grasp]      +15 프레임   IQR [+15, +15]
open  - label[release]     -2 프레임   IQR [-2, -2]
```

117 에피소드 전부 편차 0. 라벨이 그리퍼 신호에서 고정 오프셋으로 파생된 것이고,
`grasp` 구간은 "최종 접근 + 닫기" 0.94초를 뜻한다. 라벨링 문제 없음.

---

## 9. RoPE (별개 결함)

`self.to(bfloat16)`이 파라미터뿐 아니라 **버퍼**도 캐스팅하고, RoPE 주파수표 `inv_freq`가
버퍼다. bfloat16에서 0.15% 상대오차를 갖고 토큰 위치가 곱한다 — 984 토큰 시퀀스의 position
967에서 캐시된 key에 11.7%.

fold를 고친 뒤 재측정:

```
RoPE float32   1-step 0.0175   10-step 0.0086
RoPE bfloat16  1-step 0.0202   10-step 0.0110
```

**무의미하다.** 젯슨에는 stock으로 되돌리라고 권고했다. 수정 위치는
`gemma_pytorch.py`의 `to_bfloat16_for_selected_params` 안이다 (`modeling_gemma.py`가 아니다 —
HDD로 넘긴 파일은 잘못된 것이었다).

⚠️ `@dynamic_rope_update`가 매 forward마다 복구한다는 코드 주석은 **거짓**이다. 그 데코레이터는
rope_type이 "dynamic"/"longrope"일 때만 디스패치하고, Gemma는 "default"다.

부수로 `gemma_pytorch.py`의 stray `import pytest`도 제거했다 (upstream 버그. 우리 venv엔
pytest가 dev 의존성으로 있어 안 터지고, 젯슨 venv에선 터진다). `pytest.Cache`는
`transformers.cache_utils.Cache`가 맞다.

---

## 10. upstream 관계 — 정확히

| | |
|---|---|
| **Issue #958** | 2026-06-01, Ret1ehS (Nanjing University). 이 결함을 먼저 보고했고 **올바른 병합 규칙을 명시한다** — *"the runtime second einsum sums over the head dimension (N), so the equivalent merged weight uses `sum_N(lora_b)`"*. **규칙 자체는 본 작업의 기여가 아니다.** |
| **PR #960** | 2026-06-02. 여전히 **open, 미머지**. 구현은 `attn_vec`를 이름으로 아는 전용 함수에 `sum(axis=1)`을 하드코딩한다. 검증은 연산자 레벨 `max_abs`에서 끝난다. |
| **본 작업** | 규칙을 연산자 이름이 아니라 **식에서 유도**한 것, fold와 runtime이 불일치하면 변환을 중단하는 **게이트**, 그리고 잘못된 fold가 flow 적분·두 embodiment·실제 로봇 파지까지 전파되는 과정의 **정량화**. |

`convert_jax_to_pytorch_lora_merged.py`는 2026-05-24 생성(KNDG01001)으로 #958보다 일주일
빠르지만, 그때 우리 코드는 틀린 규칙이었다.

**#960이 2026-06-02부터 open 상태였고, 규칙이 공개돼 있었고, 그럼에도 우리 번들은 10주간
틀린 채로 젯슨에 나갔다.** 정보가 있어도 사고를 막지 못했다. 검사만이 막는다 — 이것이
게이트의 논거다.

#958의 두 번째 지적(MLP은 alpha/rank 스케일링을 적용하지 않음)은 우리 config가 전부
`alpha = rank`라 1.0이어서 물리지 않는다. `fold_delta`가 `scaling`을 인자로 받으므로
`alpha ≠ rank`인 config가 오면 게이트가 잡는다.

기타:

- **#984** 병합되지 않은 어댑터 키가 남으면 로드 실패시키자 — 여기 strict 로드와 같은 의도
- **#978** 변환 중 정밀도 손실 — 배제됨. 양쪽을 float32로 강제해도 소수점 셋째 자리까지 변화 없음
- **#810** closed. 작성자 자신의 정밀도 설정 실수. 무관
- **#840** 변환 후 거동 이상 보고. 증상은 부합하나 원인이 공개적으로 확정된 적 없음
- **#989** 이것일 수 없다. 해당 config는 LoRA가 전혀 없는 기본 `gemma_300m` expert 사용

---

## 11. 게이트 현황 (2026-08-15)

| | | 근거 |
|---|---|---|
| ① 결함 인과성 | 🟢 | bundle-only paired n=50 (이전 세션, 재확정 필요) |
| ② 수학적 원인 | 🟢 | Proposition 1 + Corollary 1 |
| ③ 일반 해법 | 🟢 | 변환기에 연산자 이름 0개 |
| ④ 정확성 보장 | 🟢 | 2160 + 2700 케이스 + A3 negative test |
| ⑤ 일반성 | 🟢 | 15 topology, 4 orphan set, 9개가 openpi 밖 |
| ⑥ 실기 VLA 영향 | 🔴 | 카메라 재수집 필요 |
| ⑦ 대안 대비 | 🟢 | Table 1 |
| ⑧-A 비용 (RTX) | 🟢 | 위 §6 |
| ⑧-B 비용 (Jetson) | ⏳ | 프로토콜 전달됨 |

### 남은 것

**⑧-B** — 같은 프로토콜을 젯슨에서. 새 데이터 불필요. 번들 3개
(`_RUNTIME`/`_NAIVE`/`_merged`)와 `scratchpad/gate8.py`를 그대로 쓴다.
⚠️ 조건 A는 `modeling_gemma.py`의 `o_lora` 분기가 설치돼 있어야 한다.

**⑥-A** — 같은 checkpoint를 naive/proposed 두 방식으로만 변환해 로봇 반복 시험.
새 데이터 불필요하나 **현재 파지가 불안정해 막혀 있다.**

**⑥-B** — 새 카메라 배치 → 새 수집 → fresh checkpoint → 두 갈래 변환 → paired robot trials.
독립 재현. `defective용/proposed용 모델을 따로 학습하면 안 된다` — 한 checkpoint에서
두 갈래로만 갈라야 차이가 conversion method 하나뿐이 된다.

### 권장 순서

```
① 뷰 변경 후 파일럿 1~2 에피소드        ← 파지 가시성 재측정. 몇 분
② 통과하면 본 수집
③ RTX 새 학습 → 두 갈래 변환 → parity
④ Jetson paired robot trials
```

**①이 값싼 보험이다.** 117개 다 찍고 나서 "또 안 보인다"가 되면 사이클 하나를 통째로 잃는다.

### 하지 말 것

- 기존 데이터를 증강해 "새 데이터"처럼 쓰기
- 기존 데이터로 seed 3~5개 새 학습
- n=50을 n=100, n=500으로 늘리기
- topology를 30, 50개로 늘리기
- 새 method 추가

**지금은 새 novelty를 만드는 단계가 아니라 남은 증거를 닫는 단계다.**

---

## 12. 파일·커밋 색인

### 커밋

```
f5a1e7d   Derive the fold rule from the equation, and refuse a bundle that fails it
b259608   Test the fold rule on reduction structures openpi does not contain
401f92a   State and prove the rule the converter applies
038f73e   Make the two tests measure one list, and separate the proof from the code
3f29ebd   Measure the alternatives, and say where the prior rule actually stops
6bacb94   Keep the RoPE frequency table out of the bfloat16 cast
f5d47bb   Keep the head-coupled adapter at runtime instead of folding it into the weight
d24fb4a   Correct the reason the rope alias is moved
```

### 소스

| 파일 | 내용 |
|---|---|
| `src/openpi/models/lora.py` | `make_lora_eqns`, `orphan_axes`, `standard_merge_safe` |
| `examples/convert_jax_to_pytorch_lora_merged.py` | `ADAPTER_EQNS`, `fold_delta`, `assert_merge_parity`, `merge_lora_into_base` |
| `src/openpi/models/pi0_config.py` | `attn_vec_lora_runtime` (opt-in, 기본 False) |
| `src/openpi/models_pytorch/gemma_pytorch.py` | RoPE fp32 복구, `import pytest` 제거 |
| `.../transformers_replace/.../modeling_gemma.py` | `o_lora_a/b` 런타임 경로 |
| `.../transformers_replace/.../configuration_gemma.py` | o_lora 설정 필드 |
| `examples/e7/export_bundle.py` | manifest `attn_vec_merge` |

### 문서·테스트

```
docs/LORA_FOLD_PROPOSITION.md          Proposition 1, 증명, corollary, Table 1
docs/E7_DEPLOYMENT_FIDELITY_LOG.md     이 문서
examples/lora_fold_property_test.py    2160 configurations
examples/lora_fold_topology_test.py    15 topologies / 2700 cases (FAMILY 원본)
examples/lora_fold_proposition_test.py 증명–코드 일치 (FAMILY import)
examples/lora_fold_baselines_test.py   Table 1
```

### 번들

```
checkpoints/pi05_e7_grounded_lora/e7_grounded_v1/
  19999_pytorch_lora_merged           C  equation-derived  (배포본)
  19999_pytorch_lora_merged_NAIVE     B  ordinary fold     (게이트 우회로 재생성)
  19999_pytorch_lora_merged_RUNTIME   A  runtime adapter
```

---

## 13. 철회한 주장

작업 중 내가 세웠다가 측정으로 무너진 것들. 논문에 남으면 안 되는 것들이다.

| 주장 | 실제 |
|---|---|
| "attn_vec 병합은 수학적으로 등가다" | 틀렸다. 그것이 원인이었다 |
| "PyTorch의 Gemma 산술이 JAX와 다르다" | 내 참조 구현이 expert LoRA를 통째로 빠뜨렸다 |
| "attn_vec은 접을 수 없다" | 올바른 규칙으로 정확히 접힌다 (1.9e-15) |
| "v2가 단조 개선(0.72 → 1.32 → 1.49%)" | probe set이 달랐다. 분모가 6.085° → 6.463°로 이동 |
| "`@dynamic_rope_update`가 매 forward 복구한다" | rope_type "default"에는 디스패치 안 됨 |
| "j6 29% → 99%는 손목 회전이 죽었다는 뜻" | teleop `\|dj6\|` 중앙값 0.069°/frame. 방향은 고정돼 있고 측정된 j6은 스크립트 모션의 IK 부산물 |
| "sum_N(B) 병합식이 우리 기여" | #958에 이미 있다 |
| "grasp 순간 AUC 0.80 = 이벤트를 읽는다" | sham 없는 검정. 팔이 움직이므로 아무 지점에서나 0.80 |
| "가설이 반대로 나왔다 (리드인은 원인 아님)" | 두 band의 요구량 분포가 겹치지 않아 ratio 비교 자체가 해석 불가 |
| "byte-identical" | attn_vec만 동일. 나머지는 1 ULP 차이 존재 |

### 젯슨/사용자가 정정해 준 것

- upstream 프레이밍은 좁게: #989는 이것일 수 없고, #810은 closed·무관
- "18 blocks × 2 gated residual updates = 36 residual updates"이지 "36 layers"가 아니다
- `action_out_proj` 노름비 설명은 가능하나 미증명 (비등방 사상은 같은 노름 다른 방향 입력에서 출력 노름을 바꿀 수 있다)
- 지연시간 2095ms(websocket) vs 3001ms(in-process) 비교는 무효. 같은 경로로는 +251ms (+9%)
- state는 `/xarm/joint_states` 구독 = 컨트롤러 피드백(측정값). 실행/명령 비 0.97~1.00
- `foldable`이 아니라 `standard_merge_safe` / `naive_fold_safe`
- A3 위반 시 raise는 정리의 결과가 아니라 구현의 fail-closed 동작

---

## 14. 방법 요약 (논문용 4줄)

**C1 Problem.** Tensor-structured einsum LoRA의 cross-framework 배포에서, 통상적인
matrix-style folding이 학습된 operator semantics를 보존하지 않을 수 있다. 실패는 조용하다 —
키·shape·dtype이 동일해 strict 로딩이 통과한다.

**C2 Theory.** einsum index 구조에 기반해 adapter update의 exact foldability 조건(A3)과
올바른 weight lowering을 정식화한다 (Proposition 1). `O = ∅`인 경우가 통상 규칙으로 환원된다
(Corollary 1).

**C3 System.** operator 이름에 의존하지 않는 equation-driven lowering과, runtime parity가
보장되지 않으면 번들 생성을 중단하는 fail-closed verification.

**C4 Evaluation.** synthetic operator family(15 topology / 2700 cases) → 실제 VLA action
expert(2160 configurations) → multi-step flow integration(E6/E7) → paired deployment
behavior → 실제 로봇. 추가 inference overhead 없이(+0.45%, sd 내) reference semantics 복원.

권장 문장:

> From a known OpenPI-specific merge exception, we derive an equation-driven LoRA
> lowering rule and a fail-closed parity gate, then quantify how violating this contract
> propagates from operator error to physical robot behavior.
