# GoStop V3 학습 기록: BC + DAgger → PPO → gate

작성 2026-12-01 · 진행 상황: **세 단계 모두 완료, gate 9개 항목 모두 통과** ·
test 500개는 gate에서 한 번만 썼습니다.

학습 순서와 데이터 설명은 [`README.md`](README.md)에 있습니다. 이 문서는 그 순서대로 실제로 돌린 결과와 그 과정에서 정한 것을 기록합니다.
모든 명령은 `gostop_v3/` 안에서 실행합니다.

## 요약

- **gate 통과** (5절)
  - 후보는 PPO + 안전 규칙이고, PPO는 round 2 BC로 초기화했습니다.
  - test 500개에서 **472개 성공, 평균 점수 0.924**입니다. 대조군은 217개, 0.545입니다.
  - 설계 문서의 9개 항목을 모두 만족했습니다. 충돌은 65에서 3, 위험 변경은 86에서 11, 단속 위반은 12에서 0, 출구 놓침과 시간 초과는 190에서 16으로 줄었습니다.
- **PPO** (4절): 20M step, 27.8분 걸렸습니다. 학습 시나리오 1,500개 평가에서 round 2 BC(1,168개 성공, 0.783)가 1,441개 성공, 0.941로 올랐습니다.
- **남은 일** (6절)
  - 대조군은 성공했는데 PPO가 실패한 5개 시나리오의 영상을 팀이 직접 확인합니다(설계 문서 요구).
    영상과 1차 원인 정리는 5절에 있습니다. 출구 놓침 4개는 마지막 차로 변경이 늦은 같은 패턴입니다.
  - 설계 문서와 다른 점을 분류합니다.
  - 커밋합니다.
- 규칙을 뺀 PPO는 166/500에 충돌 261입니다. 후보는 반드시 "PPO + 안전 규칙"으로 다뤄야 합니다.

1단계(BC + DAgger)와 초기값 선택:

- `python bc_dagger.py`는 54분 걸렸습니다. BC(round 0) 뒤 DAgger 2라운드를 돌았고,
  round 2의 검증 점수가 round 1보다 낮아서 멈췄습니다. 그래서 `best.pt`에는 `round1.pt`가 들어갔습니다.
- 그런데 이 선택은 검증 150개를 seed 42 하나로만 잰 점수로 정해졌고, 그 점수는 노이즈가 큽니다.
  다른 기준으로 다시 비교하니 **round 2가 가장 좋았습니다**. 기준은 다음 세 가지입니다.
  - 새 주행 seed 1–9
  - 학습 시나리오 1,350개
  - 행동을 확률적으로 뽑는 주행(PPO가 시작하는 방식)
- 그래서 **PPO 초기값은 `runs/bc_dagger/round2.pt`로 합니다.** README의 "`best.pt`로 초기화"와 다릅니다.
- **PPO는 학습 중 안전 규칙 마스킹을 켜고, 주행 seed는 풀어서**(에피소드마다 새 무작위) 학습합니다.
  2026-12-01 팀 결정이며, README의 `--fixed-draws --seed 42`와 다릅니다.
- `gostop3/ppo.py`의 critic warm-up 결함을 고쳤습니다. 원래 코드는 warm-up 중에도 엔트로피 보너스가 actor를 움직였습니다.
  이 수정은 아직 커밋하지 않았습니다.

## 0. 실행 환경

- GPU: RTX A6000 (48 GB)
- conda 환경 `tau0`: Python 3.11.17, torch 2.7.1+cu128, numpy 2.3.5
  (`requirements.txt`는 `numpy<2`를 요구하지만 테스트는 통과합니다)
- `python -m pytest -q gostop3/tests` → **27 passed** (기존 25개 + 아래 1절에서 추가한 2개)

## 1. 코드 변경: PPO critic warm-up

**문제.** README는 `--critic-warmup N`을 "처음 N번은 critic만 학습(actor 고정)"이라고 설명합니다.
그런데 원래 코드는 warm-up 중에도 손실에 엔트로피 보너스 `- ent_coef * ent`를 넣었습니다.
- Adam은 기울기 크기를 정규화하므로, 계수가 0.01로 작아도 actor는 매 스텝 lr 정도씩 움직입니다.
- `--critic-warmup 20`이면 20번 × 4 pass × 8 minibatch = 640번 업데이트 동안 BC 정책이 점점 무작위한 쪽으로 퍼집니다.
  BC 정책을 지키려고 warm-up을 넣은 목적과 반대입니다.

**수정** (`gostop3/ppo.py`, `train_ppo`의 손실):

```python
if policy_frozen:                       # warm-up: no actor term at all (the entropy bonus too)
    loss = vf_coef * loss_v
else:                                   # same expression and order as before the fix
    loss = vf_coef * loss_v - ent_coef * ent.mean() + loss_pi
```

**검증**
- 새 테스트 `test_critic_warmup_keeps_the_policy_fixed`를 넣었습니다(`--mask-train` 켬/끔 2가지).
  - warm-up 2번 동안 actor는 비트 단위로 그대로이고 critic만 바뀝니다.
  - warm-up이 끝나면 actor가 학습됩니다.
- warm-up을 쓰지 않으면(0) 수정 전과 결과가 비트 단위로 같습니다. warm-up을 쓰는 경우에만 결과가 달라집니다.
- 수정 전 코드에서는 warm-up 2번 만에 actor 가중치가 최대 4.3e-4(`--mask-train` 끔), 7.2e-4(켬) 움직였습니다.

바뀐 파일은 `gostop_v3/gostop3/ppo.py`, `gostop_v3/gostop3/tests/test_gostop3.py`입니다(커밋 전).

## 2. 1단계: BC + DAgger

```bash
python bc_dagger.py        # 기본값 그대로, 3,226초 (약 54분)
```

- 설정: 256×2 MLP, lr 1e-3, batch 4096, 2 epoch마다 검증, 6번 연속 안 오르면 멈춤(min-delta 1e-4).
  DAgger 최대 3라운드, 이어받기 2초마다, 라벨은 처음 2초만.
  플래너 탐색은 랜덤 64개 + CEM 2라운드 × 48개(elite 8), torch seed 0.
- 데이터: 정답 궤적 1,500개를 학습 1,350개와 검증 150개(상황별 30개)로 나눴습니다.
  정답 궤적의 평균 점수는 검증 0.9934, 학습 0.9916입니다.
- 검증은 정책에 안전 규칙을 켜고 argmax로 운전하며, 주행 seed는 42입니다.

### 라운드별 결과

| | round 0 (BC) | round 1 | round 2 |
|---|---|---|---|
| 학습 데이터 행 | 181,576 | 243,865 | 328,105 |
| 그중 차로 변경 라벨 | 2,700 | 3,397 | 4,611 |
| 멈춘 epoch / 가장 좋았던 epoch | 50 / 38 | 60 / 48 | 52 / 40 |
| 검증 성공 (seed 42) | 111/150 | 115/150 | 116/150 |
| 검증 점수 (seed 42) ← 라운드 선택 기준 | 0.7788 | **0.7856** | 0.7799 |
| 검증 점수 (seed 1 / 2, 참고용) | 0.7953 / 0.7866 | 0.7680 / 0.7712 | 0.7836 / 0.7943 |
| 안전 규칙이 정책의 선택을 바꾼 횟수 / 에피소드 | 39.98 | 19.31 | 28.96 |
| BC 학습 시간 | 140초 | 95초 | 142초 |

상황별 검증 점수 (seed 42):

| | A 원활 | B 정체 | C 사고 차로 | D 단속 구간 | E 저속 군집 |
|---|---|---|---|---|---|
| round 0 | 0.907 | 0.719 | 0.746 | 0.704 | 0.818 |
| round 1 | 0.995 | 0.775 | 0.698 | 0.692 | 0.767 |
| round 2 | 0.968 | 0.845 | 0.669 | 0.725 | 0.693 |

round 2(0.7799)가 round 1(0.7856)을 넘지 못해 3라운드 없이 멈췄고, `best.pt`에는 `round1.pt`가 복사됐습니다.

### DAgger 라운드

| | DAgger 1 (학생 = round 0) | DAgger 2 (학생 = round 1) |
|---|---|---|
| 학생이 학습 1,350개를 운전한 결과 | 성공 880, 점수 0.7215 | 성공 1,006, 점수 0.7750 |
| 다시 라벨을 붙일 시나리오 | 625 (실패 470 + 정답보다 0.005 넘게 낮은 성공 155) | 611 |
| 이어받는 지점 (2초마다) | 5,645 | 5,353 |
| 안전 성공을 찾은 지점 (랜덤 후 → CEM 2라운드 후) | 3,123 → 3,149 (56%) | 4,230 → 4,284 (80%) |
| 평균 최고 점수 (랜덤 / CEM 1 / CEM 2) | 0.5920 / 0.5964 / 0.5971 | 0.7250 / 0.7323 / 0.7345 |
| 성공 지점에서 플래너가 학생보다 높은 점수 | +0.3413 | +0.2505 |
| 추가된 라벨 행 | 62,289 | 84,240 |
| 안전 규칙이 막는 라벨 | 0 | 0 |
| 탐색 시간 | 약 24분 | 약 23분 |

DAgger 1의 학생(round 0)이 실패한 원인은 다음과 같습니다(한 시나리오에 여러 원인이 겹칠 수 있음).
충돌 48, 위험 차로 변경 97, 단속 위반 0, 출구 놓침 347, 시간 초과 23.

### 안전 성공을 찾은 지점이 56%뿐인 이유 (DAgger 1)

처음에는 숫자가 이상해 보여서, round 0 학생의 주행을 그대로 재현해 이어받는 지점 5,645개를 분류했습니다.
재현한 지점 수는 로그와 똑같았습니다. 이어받는 지점은 학생 주행 전체를 따라 2초마다 하나씩 찍고,
점수는 학생이 이미 운전한 앞부분까지 포함해 매깁니다. 그래서 처음부터 살릴 수 없는 지점이 많이 섞입니다.

| 지점 | 개수 | 안전 성공 가능? |
|---|---|---|
| 학생이 이어받기 전에 이미 위험 차로 변경을 함 | 500 | 불가능 (위험 변경은 되돌릴 수 없음) |
| 아직 출구 차로가 아닌데 x = 200 m까지 60 m도 안 남음 | 1,205 | 사실상 불가능 (차로 변경 한 번에 3초, 약 45–60 m) |
| 출구를 놓친 시나리오 347개에서 나온 지점 | 2,555 | 뒤쪽 지점일수록 어려움 |
| 시간 초과 시나리오 23개에서 나온 지점 | 968 | 에피소드가 길어 지점이 많고, 늦은 지점은 시간이 부족함 |

(표의 행은 서로 겹칩니다.)

- 위 두 줄만 해도 전체의 약 30%라서, 55%는 플래너가 못 찾아서가 아니라 살릴 수 있는 지점이 그 정도라는 뜻에 가깝습니다.
  CEM이 평균을 거의 올리지 못한 것(0.5920 → 0.5971)도 같은 방향을 가리킵니다.
- 평균 최고 점수 0.59는 살릴 수 없는 지점까지 넣은 평균입니다. 그런 지점은 출구 놓침 ×0.3, 위험 변경 ×0.2가 곱해집니다.
- **학습 데이터에는 문제가 없습니다.** 라벨은 안전 성공을 찾은 지점에서만 만들어집니다.
  다만 탐색 시간의 상당 부분이 살릴 수 없는 지점에 쓰입니다.

## 3. round 비교: 어느 모델로 PPO를 시작할까

**왜 다시 비교했나.** `bc_dagger.py`는 epoch과 라운드를 모두 "검증 150개, seed 42" 점수 하나로 고릅니다.
그런데 이 점수는 많이 흔들립니다.
- 시나리오 1개가 바뀌면 점수가 약 0.007 움직입니다.
- 한 번의 학습 안에서도 바로 다음 평가와 0.11씩 차이 납니다(round 1의 epoch 48은 0.7856, epoch 50은 0.6734).
- round 1과 round 2의 차이(0.0057)는 시나리오 1개 수준입니다.

**방법** (`python compare_rounds.py`, 약 7분, test 세트는 쓰지 않음, 모두 안전 규칙 켬)

| | 평가 대상 | 주행 seed | 행동 선택 |
|---|---|---|---|
| A | 검증 150 | 42 (고를 때 쓴 seed라 고른 모델에 유리) | argmax |
| B | 검증 150 | 1–9 (어떤 선택에도 쓰지 않음) | argmax |
| C | 학습 1,350 (학습 데이터를 만든 시나리오) | 42 / 1 / 2 | argmax |
| D | 검증 150 | 1–9 | 안전 규칙이 허용한 행동 중 확률적으로 뽑기 (PPO가 시작하는 방식) |

### 결과 (성공 수 / 평균 점수, seed가 여러 개면 seed별 평균)

| | round 0 | round 1 (`best.pt`) | round 2 |
|---|---|---|---|
| A. 검증, seed 42 | 111 / 0.779 | 115 / **0.786** | 116 / 0.780 |
| B. 검증, seed 1–9 | 111.4 / 0.787 | 112.4 / 0.772 | **118.2 / 0.792** |
| C. 학습 1,350, seed 42/1/2 | 880 / 0.722 | 1,007 / 0.776 | **1,068 / 0.787** |
| D. 검증, 확률적 행동, seed 1–9 | 114.0 / 0.792 | 130.4 / 0.863 | **139.1 / 0.892** |

B의 세부 결과 (검증 150, seed 1–9 평균):

| | 충돌 | 위험 변경 | 출구 놓침 | 시간 초과 | 규칙 개입 / 에피소드 | 차로 변경 / 에피소드 |
|---|---|---|---|---|---|---|
| round 0 | 1.4 | 8.7 | 29.6 | 2.4 | 43.1 | 1.80 |
| round 1 | 2.4 | 4.4 | 30.7 | 0.3 | 20.8 | 1.84 |
| round 2 | 2.0 | 4.8 | 21.6 | 3.4 | 27.5 | 1.90 |

B의 상황별 점수:

| | A 원활 | B 정체 | C 사고 차로 | D 단속 구간 | E 저속 군집 |
|---|---|---|---|---|---|
| round 0 | 0.914 | 0.726 | **0.762** | 0.698 | **0.833** |
| round 1 | 0.971 | 0.735 | 0.689 | 0.720 | 0.745 |
| round 2 | 0.969 | **0.855** | 0.691 | **0.745** | 0.702 |

B의 seed별 평균 점수:

| | 최저 | 최고 |
|---|---|---|
| round 0 | 0.765 | 0.801 |
| round 1 | 0.754 | 0.788 |
| round 2 | 0.776 | 0.810 |

round 1의 seed 42 점수(0.786)는 다른 seed 9개 범위(0.754–0.788)의 꼭대기입니다. 1등은 운이었습니다.

B의 짝지은 차이 (검증 150개 시나리오별로 seed 1–9 평균을 낸 뒤 차이를 구하고, 시나리오를 10,000번 다시 뽑아 95% 구간을 계산):

| | 점수 차 [95% 구간] | 성공률 차 [95% 구간] |
|---|---|---|
| round 1 − round 0 | −0.0145 [−0.061, +0.031] | +0.007 [−0.056, +0.070] |
| round 2 − round 1 | +0.0203 [−0.017, +0.057] | +0.039 [−0.022, +0.097] |
| round 2 − round 0 | +0.0058 [−0.047, +0.057] | +0.045 [−0.027, +0.119] |

C의 세부 결과 (학습 1,350, 주행 seed마다):

| | seed | 성공 | 점수 | 충돌 | 위험 변경 | 출구 놓침 | 시간 초과 |
|---|---|---|---|---|---|---|---|
| round 0 | 42 / 1 / 2 | 880 / 871 / 889 | 0.722 / 0.719 / 0.726 | 48 / 42 / 49 | 97 / 86 / 97 | 347 / 365 / 338 | 23 / 26 / 26 |
| round 1 | 42 / 1 / 2 | 1,006 / 1,000 / 1,014 | 0.775 / 0.773 / 0.780 | 30 / 25 / 27 | 39 / 39 / 39 | 290 / 298 / 285 | 3 / 7 / 3 |
| round 2 | 42 / 1 / 2 | 1,064 / 1,073 / 1,067 | 0.787 / 0.788 / 0.786 | 26 / 28 / 29 | 26 / 23 / 23 | 208 / 201 / 205 | 32 / 30 / 28 |

### 해석

- **검증 150개 argmax(B)로는 세 모델의 차이를 확정할 수 없습니다.** 95% 구간이 모두 0을 포함합니다.
  seed를 9개로 늘려도, 검증 시나리오가 150개뿐이라는 한계는 그대로입니다.
- **학습 1,350개(C)에서는 라운드마다 꾸준히 좋아집니다.** 출구 놓침 347 → 290 → 205, 위험 변경 97 → 39 → 24로 줄었습니다.
  seed 1·2에서도 같으므로 seed 42의 교통을 외운 결과는 아닙니다. 다만 라벨을 만든 시나리오에서 잰 값입니다.
- **확률적 행동(D)에서는 차이가 큽니다.** 성공률이 76% → 87% → 93%로 오릅니다.
  PPO는 `--mask-train`으로 허용된 행동 중에서 확률적으로 뽑으며 시작하므로, 초기값을 고를 때 가장 관련 있는 기준입니다.
  (D의 신뢰구간은 계산하지 않았습니다. D에서 규칙 개입이 0인 것은 처음부터 허용된 행동 중에서만 뽑기 때문입니다.)
- **round 2의 약점**
  - argmax로 운전할 때 저속 군집(0.833 → 0.702)과 사고 차로(0.762 → 0.691)가 round 0보다 낮습니다.
  - 학습 시나리오의 시간 초과가 round 1의 3개에서 30개 안팎으로 늘었습니다. 멈춰 서서 시간을 다 쓰는 경우가 생겼다는 뜻입니다.
  - 대신 정체 상황은 0.726에서 0.855로 크게 좋아졌습니다.

### 결정

**PPO 초기값 = `runs/bc_dagger/round2.pt`.** 이유는 세 가지입니다.
- 어떤 선택에도 쓰지 않은 seed(B)에서 성공과 점수가 가장 높습니다.
- 학습 시나리오(C)에서 가장 좋습니다.
- PPO가 시작하는 방식(D)에서 차이가 가장 큽니다.

README의 "`best.pt`로 초기화"와 다르다는 점은 팀이 알고 있어야 합니다.
`best.pt` 파일은 그대로 두었습니다(= round 1).

## 4. 2단계: PPO (round 2로 초기화)

팀 결정(2026-12-01): 학습 중 안전 규칙 마스킹은 켜고(`--mask-train`) 이것 하나만 학습합니다.
학습계획서에 있던 "마스킹 끄고 학습(H1 b)"과의 비교는 하지 않습니다. 주행 seed는 풉니다(`--fixed-draws` 없음).

```bash
python lab.py ppo --init runs/bc_dagger/round2.pt --mask-train --seed 0 \
    --critic-warmup 20 --lr 1e-4 --steps 20e6 --out runs/ppo_bc_dagger_r2.pt
```

- **seed를 푸는 이유** (학습계획서 ③, 설계 문서의 Commitment)
  - seed는 정답 궤적과 DAgger 라벨을 만들 때만 고정합니다. 플래너가 같은 행동을 다시 재생해 같은 상태를 얻어야 하기 때문이고, PPO에는 그런 조건이 없습니다.
  - 고정하면 학습 시나리오 1,500개가 각각 약 71번씩 똑같은 교통으로 반복됩니다.
    round 2의 평균 에피소드가 187 step이므로 20M step은 약 10.7만 에피소드입니다.
    그러면 PPO가 특정 타이밍을 외울 수 있습니다.
  - 풀어도 출발점은 나빠지지 않습니다. round 2는 seed 42에 맞춰져 있지 않습니다.
    학습 1,350개에서 seed 42/1/2의 성공이 1,064/1,073/1,067이었습니다.
  - seed가 고정하던 것은 주변 차량이 무작위로 차로를 바꾸는 시점과 방향뿐입니다.
    차량 배치, 속도, 운전자 성향, 사고, 단속 구간은 시나리오 데이터에 있어 변하지 않습니다.
  - `--seed 0`은 PPO의 torch seed와 시나리오를 뽑는 순서만 정합니다(설계 문서의 값).
- **설정** (`runs/ppo_bc_dagger_r2.log.json`의 `hparams`)
  - 512 env × 64 step = 반복당 32,768 step, 20M step이면 611번 반복합니다.
  - lr 1e-4에서 0까지 선형 감소, 4 pass × 8 minibatch, clip 0.2, γ 0.99, λ 0.95, 엔트로피 계수 0.01, value 계수 0.5.
  - 네트워크는 BC에서 이어받은 256×2입니다. 설계 문서에는 128×2로 적혀 있습니다(6절에서 정리).
  - critic warm-up 20번(약 66만 step) 동안 actor는 그대로입니다. 1절의 수정이 들어간 코드로 돌렸습니다.
- 10번 반복마다 학습 시나리오 1,500개 전부를 평가해 로그에 찍습니다(주행 seed 0, 안전 규칙 켬, argmax). test는 쓰지 않습니다.

### 실행

- 2026-12-01 20:46–21:14, **27.8분**, 611번 반복(20.02M step). GPU를 다른 작업과 나눠 쓴 상태였습니다.
- 결과 파일
  - `runs/ppo_bc_dagger_r2.pt`: 모델
  - `runs/ppo_bc_dagger_r2.log.json`: 반복별 기록
  - `runs/ppo_bc_dagger_r2_learning.png`: 학습 곡선
  - `runs/ppo_bc_dagger_r2.txt`: 화면 출력 전체

### 학습 시나리오 평가 (1,500개, 주행 seed 0, 안전 규칙 켬, argmax)

| 반복 | 성공 | 점수 | 충돌 | 위험 변경 | 출구 놓침 |
|---|---|---|---|---|---|
| 10 = 20 (warm-up, round 2 BC 그대로) | 1,168 | 0.783 | 27 | 36 | 235 |
| 30 (actor 학습 시작 직후) | 764 | 0.637 | 43 | 25 | 668 |
| 40 | 867 | 0.689 | 37 | 18 | 580 |
| 60 | 1,064 | 0.781 | 21 | 26 | 377 |
| 100 | 1,194 | 0.837 | 18 | 33 | 249 |
| 200 | 1,311 | 0.889 | 14 | 27 | 122 |
| 300 | 1,365 | 0.905 | 13 | 13 | 101 |
| **610 (마지막 평가)** | **1,441** | **0.941** | **12** | **15** | **32** |

10번마다 찍힌 평가 61개 전체는 부록 C에 있습니다.

![PPO 학습 곡선](gostop_v3/runs/ppo_bc_dagger_r2_learning.png)

(그림 세 칸은 학습 에피소드 보상, 평가 점수, 책임 충돌 + 위험 변경 비율입니다.
범례의 "평가 시나리오"는 비어 있습니다. gate 전에는 test를 쓰지 않기 때문입니다.)

### 해석

- **warm-up 수정이 제대로 작동했습니다.** 10번째와 20번째 평가가 소수점까지 똑같습니다. 처음 20번 동안 actor가 실제로 고정돼 있었다는 뜻입니다.
- **actor를 풀자 처음엔 잠깐 나빠졌습니다.**
  - 30–40번째에 점수가 0.64–0.69까지 떨어졌습니다. 주로 출구 놓침이 늘었습니다(235 → 668).
  - 60–70번째쯤 BC 수준으로 돌아왔고, 그 뒤로는 꾸준히 올랐습니다.
  - warm-up 20번이 끝난 뒤에도 value loss가 아직 컸습니다(21–40번 평균 0.72, 301–611번 평균 0.22).
    warm-up을 더 길게 하면 이 하락이 줄어드는지는 실험하지 않았습니다.
- **PPO 업데이트 크기는 안정적이었습니다.** approx_kl은 최대 0.0042, clip 비율은 최대 4.3%였습니다.
- **엔트로피**는 앞쪽 절반은 0.6 근처였고, 마지막 300번은 평균 0.82로 올랐습니다. argmax 평가는 그동안에도 계속 좋아졌습니다.
- **가장 크게 준 것은 출구 놓침입니다**(235 → 32). 충돌은 27에서 12로, 위험 변경은 36에서 15로 줄었습니다.

### 모델 선택: 하지 않음

- PPO 모델은 하나이므로 그대로 gate로 갑니다. 저장된 모델은 마지막 611번째 반복 것입니다.
- 평가가 가장 높았던 것은 590번째의 0.943이고, 마지막 평가(610번째)는 0.941입니다. 중간 모델은 저장하지 않으며, 고르지도 않았습니다.
- 확인 결과 PPO는 출발점(round 2 BC, 0.783)보다 좋아졌습니다.

## 5. 3단계: gate (2026-12-01, 한 번만)

```bash
python lab.py compare --model runs/ppo_bc_dagger_r2.pt     # CPU, 약 1분
```

- test 500개(상황별 100개)를 평가합니다.
  - 주행 seed는 0이고, 대조군(217/500)을 잰 조건과 같습니다.
  - 행동은 argmax로 고르고, 리셋 없이 모든 에피소드를 셉니다.
- 후보는 설계 문서대로 **PPO + 안전 규칙**입니다. `_norule` 행은 규칙을 뺀 진단용이며 gate 판정에 쓰지 않습니다.
- 결과 파일
  - `runs/comparison.json`, `.csv`, `_by_type.csv`, `.png`
  - `runs/failure_review_ppo_bc_dagger_r2.csv`

### 결과: gate 9개 항목 모두 통과

설계 문서(r2)의 gate 표 그대로입니다. 모든 항목이 성립해야 통과입니다(책임 충돌과 전체 충돌은 각각 한 항목).

| 항목 | 대조군 (현재 간격 규칙) | PPO + 안전 규칙 | 기준 | 판정 |
|---|---|---|---|---|
| 성공 시나리오 | 217 / 500 | **472 / 500** | 증가 | 통과 |
| 평균 점수 | 0.5447 | **0.9240** | 증가 | 통과 |
| 위험 차로 변경 시나리오 | 86 | **11** | 감소 | 통과 |
| 책임 충돌 시나리오 | 65 | **3** | 같거나 개선 | 통과 |
| 전체 충돌 시나리오 | 65 | **3** | 같거나 개선 | 통과 |
| 단속 구간 위반 시나리오 | 12 | **0** | 같거나 개선 | 통과 |
| 출구 놓침 + 시간 초과 | 190 (184 + 6) | **16** (15 + 1) | 같거나 개선 | 통과 |
| 상황별 성공 A–E | 79 / 37 / 19 / 42 / 40 | **97 / 93 / 91 / 96 / 95** | 각각 ≥ 대조군 − 5 | 통과 |
| 둘 다 성공한 시나리오의 시간 효율 (212개) | 0.964 | **0.974** | ≥ 대조군 − 0.05 | 통과 |

- **대조군 재측정이 설계 문서의 숫자와 모두 같습니다.** 217, 0.5447, 86, 65/65, 12, 190, 79/37/19/42/40, 0.964(대조군 성공 217개 기준).
  설계 문서는 후보를 판정하기 전에 이 확인을 요구합니다.
- 평균 점수 95% 구간: 대조군 [0.509, 0.580], PPO [0.907, 0.940].
  시나리오별 점수 차는 +0.379, 95% 구간은 [+0.344, +0.414]입니다(500개를 10,000번 다시 뽑은 bootstrap).

전체 정책 비교 (test 500개):

| 정책 | 성공 | 점수 | 충돌 | 위험 변경 | 단속 위반 | 출구 놓침 | 시간 초과 |
|---|---|---|---|---|---|---|---|
| 차로 유지 (참고선) | 0 | 0.300 | 0 | 0 | 0 | 500 | 0 |
| **현재 간격 규칙 (대조군)** | 217 | 0.545 | 65 | 86 | 12 | 184 | 6 |
| 예측 간격 규칙 (참고) | 131 | 0.469 | 4 | 2 | 8 | 362 | 3 |
| 간격 맞춤 규칙 (참고) | 310 | 0.694 | 2 | 2 | 13 | 144 | 37 |
| **PPO + 안전 규칙 (후보)** | **472** | **0.924** | 3 | 11 | 0 | 15 | 1 |
| PPO, 규칙 없음 (진단용) | 166 | 0.361 | 261 | 261 | 0 | 0 | 0 |

![gate 비교](gostop_v3/runs/comparison.png)

(첫 그래프의 y축 라벨 "[개 / 300]"은 그림 코드(`gostop3/viz.py`)에 고정된 오래된 라벨입니다. test는 500개이고, 막대 값은 맞습니다.)

### 상황별 결과 (test 100개씩)

| 상황 | 성공 대조군 → PPO | 점수 대조군 → PPO | PPO 실패 내역 |
|---|---|---|---|
| A 원활 | 79 → 97 | 0.852 → 0.979 | 출구 놓침 3 |
| B 정체 | 37 → 93 | 0.516 → 0.924 | 위험 변경 7 (7개 모두 출구에는 들어감) |
| C 사고 차로 | 19 → 91 | 0.272 → 0.833 | 출구 놓침 5, 위험 변경 2, 충돌 1, 시간 초과 1 |
| D 단속 구간 | 42 → 96 | 0.565 → 0.967 | 출구 놓침 4 (그중 1개는 위험 변경도) |
| E 저속 군집 | 40 → 95 | 0.520 → 0.918 | 충돌 2 (그중 1개는 위험 변경도), 출구 놓침 3 |

### 성공과 실패 내역 (test 500개, 대조군과 비교)

여기서는 실패한 시나리오마다 **대표 원인 하나**만 셉니다.
원인이 여럿이면 **충돌 > 위험 변경 > 단속 위반 > 시간 초과 > 출구 놓침** 순서로 앞선 것을 씁니다.
그래서 한 열을 더하면 500(상황별은 100)이 됩니다.
gate 표는 원인마다 따로 세기 때문에 숫자가 다릅니다(예: gate의 위험 변경 86 → 11). gate 표에서는 위험 변경과 출구 놓침이 함께 난 시나리오가 양쪽에 모두 들어갑니다.
값은 `runs/comparison.json`의 시나리오별 결과에서 계산했습니다.

전체:

| 결과 | 대조군 | PPO + 안전 규칙 |
|---|---|---|
| **성공** | **217** | **472** |
| 충돌 | 65 | 3 |
| 위험 차로 변경 | 29 | 10 |
| 단속 구간 위반 | 12 | 0 |
| 시간 초과 | 6 | 1 |
| 출구 놓침 | 171 | 14 |
| **실패 합계** | **283** | **28** |

상황별 (각 100개, 대조군 → PPO):

| 상황 | 성공 | 충돌 | 위험 변경 | 단속 위반 | 시간 초과 | 출구 놓침 | 실패 합계 |
|---|---|---|---|---|---|---|---|
| A 원활 | 79 → **97** | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 21 → 3 | 21 → 3 |
| B 정체 | 37 → **93** | 8 → 0 | 11 → 7 | 0 → 0 | 0 → 0 | 44 → 0 | 63 → 7 |
| C 사고 차로 | 19 → **91** | 46 → 1 | 8 → 2 | 0 → 0 | 6 → 1 | 21 → 5 | 81 → 9 |
| D 단속 구간 | 42 → **96** | 0 → 0 | 0 → 1 | 12 → 0 | 0 → 0 | 46 → 3 | 58 → 4 |
| E 저속 군집 | 40 → **95** | 11 → 2 | 10 → 0 | 0 → 0 | 0 → 0 | 39 → 3 | 60 → 5 |
| **합계** | **217 → 472** | 65 → 3 | 29 → 10 | 12 → 0 | 6 → 1 | 171 → 14 | 283 → 28 |

시나리오별 짝 비교:

| 상황 | 둘 다 성공 | PPO만 성공 | 대조군만 성공 | 둘 다 실패 |
|---|---|---|---|---|
| A 원활 | 76 | 21 | 3 | 0 |
| B 정체 | 37 | 56 | 0 | 7 |
| C 사고 차로 | 19 | 72 | 0 | 9 |
| D 단속 구간 | 41 | 55 | 1 | 3 |
| E 저속 군집 | 39 | 56 | 1 | 4 |
| **합계** | **212** | **260** | **5** | **23** |

- **PPO만 성공한 260개**에서 대조군이 실패한 원인은 출구 놓침 157, 충돌 60, 위험 변경 28, 단속 위반 11, 시간 초과 4입니다.
- **대조군만 성공한 5개**에서 PPO는 출구 놓침 4, 충돌 1이었습니다. 바로 아래 실패 검토와 `runs/gate_gifs/3_regressed/`가 이 5개입니다.

둘 다 실패한 23개 (행: 대조군 원인, 열: PPO 원인):

| 대조군 \ PPO | 충돌 | 위험 변경 | 시간 초과 | 출구 놓침 | 합계 |
|---|---|---|---|---|---|
| 충돌 | 1 | 0 | 0 | 4 | 5 |
| 위험 변경 | 0 | 0 | 1 | 0 | 1 |
| 단속 위반 | 0 | 1 | 0 | 0 | 1 |
| 시간 초과 | 0 | 0 | 0 | 2 | 2 |
| 출구 놓침 | 1 | 9 | 0 | 4 | 14 |
| **합계** | 2 | 10 | 1 | 10 | 23 |

PPO의 실패 28개는 세 가지로 모입니다.
- **출구 놓침 14개**: 다섯 상황에 고르게 있습니다. 대조군만 성공한 4개를 영상으로 보면 마지막 차로 변경이 늦은 패턴이었습니다(아래 실패 검토).
  나머지 10개도 같은 원인인지는 확인하지 않았습니다.
- **정체 상황의 위험 변경 7개**: 7개 모두 출구에는 들어갔지만, 위험 판정 때문에 점수가 0.2배가 됐습니다.
- **충돌 3개**: 저속 군집 2개, 사고 차로 1개입니다.

### 실패 검토: 대조군은 성공했는데 PPO는 실패한 5개

영상: `gostop_v3/runs/gate_gifs/3_regressed/` (위 줄 대조군, 아래 줄 PPO + 안전 규칙. 만드는 방법은 바로 아래 "영상" 절)

| 시나리오 | 상황 | PPO 결과 | 대조군 점수 | 무슨 일이 있었나 (영상과 차로·속도 그래프로 확인) |
|---|---|---|---|---|
| `gostop3_s15500512_00197` | A 원활 | 출구 놓침 (0.3) | 1.000 | 2차로에서 22 m/s로 달리다 2→3차로 변경을 8초에야 시작해, 200 m에서 아직 차로 변경 중 |
| `gostop3_s15500512_00510` | A 원활 | 출구 놓침 (0.3) | 1.000 | 2차로에서 3차로로 끝내 못 옮기고 22 → 8.5 m/s로 감속만 하다 2차로로 200 m 통과 |
| `gostop3_s15500512_01048` | A 원활 | 출구 놓침 (0.3) | 1.000 | 00197과 같음 (8초에 2→3차로 시작, 200 m에서 변경 중) |
| `gostop3_s15500512_01394` | E 저속 군집 | 충돌 + 위험 변경 (0) | 0.947 | 2→3차로로 옮기는 도중(8.2초, x = 122 m) 2차로 앞 트럭 뒤에 닿음. 안전 규칙이 허용한 변경이었음 |
| `gostop3_s15500512_01944` | D 단속 구간 | 출구 놓침 (0.3) | 0.979 | 2→3차로 변경을 9초에 시작해, 앞 범퍼가 200 m를 지날 때 아직 변경 중(거의 끝나 가던 상태) |

- **출구 놓침 4개는 같은 패턴입니다.**
  - PPO는 1→2차로 변경을 3초 안에 끝낸 뒤 2차로에서 빠르게(최대 22 m/s) 달리고, 마지막 변경을 늦게 시작합니다.
  - 그 사이 3차로 틈이 안 나면 남은 거리가 모자랍니다.
  - 대조군은 더 낮은 속도(대체로 14–16 m/s)로 달리며 6–7초에 3차로 변경을 끝냅니다.
  - 학습 시나리오에서 출구 놓침이 235 → 32로 크게 줄었지만, 남은 실패도 대부분 이 유형입니다.
- **충돌 1개는 안전 규칙이 모든 충돌을 막지는 못한다는 사례입니다.** 규칙이 허용한 차로 변경 도중에 났습니다.
- 이 분석은 영상과 차로·속도 그래프로 한 1차 정리입니다. 팀이 영상을 직접 보고 확인해야 합니다.
- 나머지 실패 23개(둘 다 실패)는 `runs/failure_review_ppo_bc_dagger_r2.csv`에 없습니다. 이 파일은 결과가 갈린 시나리오만 담습니다.
  23개 목록은 `runs/comparison.json`의 시나리오별 값으로 뽑을 수 있습니다.

### 영상 (발표·검토용 GIF 18개)

```bash
python make_gate_gifs.py            # 약 1분 30초, runs/gate_gifs/ 에 GIF + 마지막 장면 PNG + index.json/index.md
python make_gate_gifs.py --speed 2  # 2배속
```

- **gate가 센 주행 그대로입니다.** test 시나리오, 주행 seed 0, argmax입니다.
  스크립트가 GIF마다 점수와 결과가 `runs/comparison.json`과 같은지 확인합니다(다르면 멈춤).
- **화면**
  - 한 시나리오를 정책별로 한 줄씩 보여주고, 카메라는 줄마다 자기 자차를 따라갑니다.
  - 실제 속도이고(0.3초마다 한 장면), 마지막 장면을 2.5초 보여줍니다.
  - 위험 차로 변경과 단속 구간 위반은 판정된 순간부터 빨간 표시가 뜹니다. 끝나면 결과(SUCCESS / CONTACT / MISSED EXIT 등)가 뜹니다.
  - 라벨은 발표 슬라이드에 맞춰 영어입니다. 크기는 890×508 px(두 줄)이고, 예전 발표 자료 GIF와 폭이 같습니다.

| 폴더 | 무엇 | 고른 방법 | 개수 |
|---|---|---|---|
| `1_improved/` | 대조군 실패, **PPO + 안전 규칙 성공** | 예전 발표 자료의 대조군 실패 슬라이드에 쓴 5개(상황별 1개, PPO가 5개 모두 성공) + 그 슬라이드에 없는 대조군의 안전 실패(충돌 → 위험 변경 → 단속 위반 중 먼저 있는 것) 상황별 1개, 대조군 주행 길이가 중앙값에 가장 가까운 것 | 8 |
| `2_rule_recovery/` | **같은 PPO**인데 안전 규칙을 끄면 충돌, 켜면 성공 | 상황별 1개, 규칙 끈 주행 길이가 중앙값에 가장 가까운 것 (1번 폴더와 겹치지 않게) | 5 |
| `3_regressed/` | 대조군 성공, PPO 실패 (gate 실패 검토) | 전부 | 5 |

1번 폴더 (대조군 → PPO + 안전 규칙):

| 상황 | 시나리오 | 대조군 | PPO + 안전 규칙 |
|---|---|---|---|
| A 원활 | 00153 (발표 자료) | 출구 놓침, 11.1초 | 성공 1.000, 9.5초 |
| B 정체 | 00890 (발표 자료) | 출구 놓침, 13.6초 | 성공 1.000, 16.1초 |
| B 정체 | 01026 | 충돌, 6.5초 | 성공 0.975, 23.0초 |
| C 사고 차로 | 00846 (발표 자료) | 사고 정차 차량에 충돌, 4.9초 | 성공 0.736, 24.2초 |
| D 단속 구간 | 00111 (발표 자료) | 출구 놓침, 11.5초 | 성공 1.000, 9.7초 |
| D 단속 구간 | 00470 | 단속 구간 위반 + 출구 놓침, 11.5초 | 성공 1.000, 10.5초 |
| E 저속 군집 | 01910 (발표 자료) | 출구 놓침, 12.1초 | 성공 0.957, 14.1초 |
| E 저속 군집 | 01590 | 충돌, 5.9초 | 성공 0.979, 14.6초 |

2번 폴더 (같은 PPO, 규칙 끔 → 켬): A 00169, B 00636, C 00152, D 01369, E 00375. 다섯 개 모두 규칙을 끄면 충돌하고, 켜면 성공합니다.

- **2번 폴더를 발표에 쓸 때 주의할 점이 있습니다.** "규칙을 끈 PPO"는 따로 학습한 정책이 아닙니다.
  마스킹을 켜고 학습한 같은 네트워크에서 규칙만 뺀 것이라, 막힌 행동의 확률은 처음부터 학습되지 않았습니다.
  그래서 "안전 규칙이 PPO를 구했다"보다 "PPO와 안전 규칙은 한 쌍으로 학습·운용된다"가 정확한 설명입니다.
- C 사고 차로(00846)는 PPO가 성공하지만 출구까지 24.2초가 걸려 시간 점수가 깎였습니다(0.736). 늦어진 이유는 따로 보지 않았습니다.

### 해석과 주의

- **이 통과는 이 시뮬레이터 안에서의 개선입니다.** test 시나리오는 학습에 쓰지 않았지만 같은 생성기에서 나왔습니다(설계 문서의 문장).
- **학습과 test의 차이는 작습니다.** 성공률은 학습 1,441/1,500(96.1%), test 472/500(94.4%)입니다.
  점수는 0.941과 0.924입니다. 설계 문서상 진단용이며 gate 항목은 아닙니다.
- **PPO는 안전 규칙과 함께여야 합니다.**
  - 규칙을 빼면(진단용 `_norule`) 166/500 성공에 충돌이 261개입니다.
  - `--mask-train`으로 학습하면 규칙이 막은 행동의 확률은 학습되지 않습니다. 그래서 그 행동이 argmax로 나올 수 있습니다.
  - 규칙이 PPO의 argmax를 바꾼 횟수는 에피소드당 평균 47.7 step입니다(평균 길이 149 step). 상황별로는 원활 8.5, 사고 차로 81.6입니다.
  - 이것은 "규칙이 PPO의 실수를 그만큼 막았다"는 뜻이 아닙니다. 마스크 안에서 고른 argmax가 곧 학습된 정책이기 때문에 생기는 값입니다.
  - 발표에서는 후보를 설계 문서대로 "PPO + 안전 규칙"으로 불러야 합니다. PPO 혼자 운전하는 것처럼 말하면 안 됩니다.
- **남은 약점**
  - 정체의 위험 변경 7개: 정체 실패 7개가 모두 이것입니다.
  - 사고 차로: 성공 91로 다섯 상황 중 가장 낮습니다.
  - 충돌 3개: 저속 군집 2, 사고 차로 1이며 모두 책임 충돌입니다.
- **급제동 시간**(감속 ≤ −3 m/s²로 보낸 시간, 에피소드 평균)은 PPO 4.0초, 대조군 3.2초, 간격 맞춤 규칙 3.7초입니다. gate 항목은 아닙니다.

## 6. 팀에서 정할 것

1. **실패 검토 영상 5개 확인과 발표용 영상 고르기.**
   - 영상은 만들어 두었습니다(`runs/gate_gifs/`, 5절 "영상").
   - 정할 것: 실패 5개의 1차 원인 정리가 맞는지, 그리고 1번·2번 폴더 중 무엇을 슬라이드에 넣을지.
2. **설계 문서와 다른 점 분류.** 설계 문서는 모든 차이를 다섯 가지로 분류하라고 합니다.
   분류는 assumption broken / spec defect / implementation defect / declared criterion change / kept입니다.
   지금까지의 차이는 다음과 같습니다.

   | 차이 | 설계 문서 | 실제 | 분류 후보 |
   |---|---|---|---|
   | PPO 초기화 | 처음부터 / 참고 규칙 BC 중 학습 시나리오 성공으로 선택 | 정답 궤적 BC + DAgger round 2 하나 | declared criterion change |
   | 마스킹 비교(H1) | 마스킹 켬/끔 두 가지 학습 (학습계획서) | 켬 하나만 (팀 결정) | declared criterion change |
   | 네트워크 크기 | 2층 128 | 2층 256 (BC에서 이어받음) | declared criterion change 또는 kept |
   | critic warm-up | 처음 N번 critic만 학습 | 원래 코드는 엔트로피 보너스가 actor를 움직임 → 수정 | implementation defect |

   README와 다른 점도 있습니다. README는 `best.pt`(= round 1)로 초기화하고 `--fixed-draws --seed 42`로 학습하라고 하지만,
   실제로는 `round2.pt`로 초기화하고 seed를 풀었습니다. README를 고칠지도 정해야 합니다.
3. **커밋.** 아직 아무것도 커밋하지 않았습니다. 대상은 다음과 같습니다.
   - `ppo.py`, 테스트 파일
   - `compare_rounds.py`, `runs/bc_dagger_compare.txt`
   - `readme_train.md`
   - `runs/ppo_bc_dagger_r2.{txt,log.json}`, `runs/ppo_bc_dagger_r2_learning.png`
   - `runs/comparison*`, `runs/failure_review_*.csv`
4. **모델 파일 공유.** `.gitignore`가 `*.pt`와 `runs/bc_dagger*/`를 제외하므로 `round*.pt`, `best.pt`, `ppo_bc_dagger_r2.pt`, DAgger 라벨, 1단계 로그는 git으로 공유되지 않습니다. 따로 전달해야 합니다.
   `bc_dagger.py`나 PPO를 다시 돌렸을 때 똑같은 모델이 나오는지는 확인하지 않았습니다.
5. (선택, 우선순위 낮음) 1단계 개선
   - DAgger 3라운드(학습 시나리오 성능이 아직 오르는 중이었음)
   - 라운드·epoch 선택을 여러 seed 평균으로 하기
   - 살릴 수 없는 이어받기 지점 건너뛰기

## 7. 파일

| 파일 | 내용 | git |
|---|---|---|
| `readme_train.md` | 이 문서 | 새 파일 |
| `gostop_v3/gostop3/ppo.py`, `gostop_v3/gostop3/tests/test_gostop3.py` | warm-up 수정과 테스트 | 수정됨 |
| `gostop_v3/compare_rounds.py` | 3절 round 비교 스크립트 | 새 파일 |
| `gostop_v3/runs/bc_dagger_compare.txt` | 3절 비교 출력 | 새 파일 |
| `gostop_v3/runs/bc_dagger/log.txt`, `summary.json`, `split.json` | 1단계 로그, 라운드별 기록, 학습/검증 분할 | 제외됨 |
| `gostop_v3/runs/bc_dagger/round0.pt`, `round1.pt`, `round2.pt`, `best.pt` | 라운드별 모델 (`best.pt` = `round1.pt`) | 제외됨 |
| `gostop_v3/runs/bc_dagger/dagger_round1.npz`, `dagger_round2.npz` | DAgger로 추가한 라벨 | 제외됨 |
| `gostop_v3/runs/ppo_bc_dagger_r2.pt` | PPO 모델 (gate 후보) | 제외됨 |
| `gostop_v3/runs/ppo_bc_dagger_r2.log.json`, `ppo_bc_dagger_r2.txt`, `ppo_bc_dagger_r2_learning.png` | PPO 반복별 기록, 화면 출력, 학습 곡선 | 새 파일 |
| `gostop_v3/runs/comparison.json`, `.csv`, `_ko.csv`, `_by_type.csv`, `_by_type_ko.csv`, `.png` | gate 결과 (시나리오별 값은 json) | 새 파일 |
| `gostop_v3/runs/failure_review_ppo_bc_dagger_r2.csv` (+ `_norule`, `projected_gap`) | 대조군과 결과가 갈린 시나리오 | 새 파일 |
| `gostop_v3/make_gate_gifs.py` | 5절 영상 생성 스크립트 | 새 파일 |
| `gostop_v3/runs/gate_gifs/` (`1_improved/`, `2_rule_recovery/`, `3_regressed/`, `index.json`, `index.md`) | GIF 18개 + 마지막 장면 PNG, 목록 (합계 8.1 MB) | 새 파일 |

## 부록 A. `bc_dagger.py` 로그 전문 (`runs/bc_dagger/log.txt`)

<details>
<summary>펼치기 (106줄)</summary>

```text
[      0s] args {'data': 'data/expert_train_seed42_best3.npz', 'out': 'runs/bc_dagger', 'n_val': 30, 'hidden': 256, 'layers': 2, 'lr': 0.001, 'batch': 4096, 'max_epochs': 300, 'eval_every': 2, 'patience': 6, 'min_delta': 0.0001, 'rounds': 3, 'gap': 0.005, 'every': 20, 'seg': 20, 'n_random': 64, 'cem_rounds': 2, 'cem_new': 48, 'cem_elite': 8, 'chunk': 30000, 'rng': 0, 'torch_seed': 0}
[      0s] scenarios: train 1350, val 150; expert val score 0.9934, expert train score 0.9916
[      1s] round 0: 181576 rows (2700 lane-change labels)
[      7s] r0 epoch   2  loss 0.9356  acc 0.5887  acc(lane change) 0.004  val success 0/150  val score 0.3000  *
[     12s] r0 epoch   4  loss 0.8354  acc 0.6434  acc(lane change) 0.366  val success 38/150  val score 0.4210  *
[     17s] r0 epoch   6  loss 0.7561  acc 0.6782  acc(lane change) 0.491  val success 49/150  val score 0.4837  *
[     22s] r0 epoch   8  loss 0.7083  acc 0.6974  acc(lane change) 0.556  val success 69/150  val score 0.5851  *
[     27s] r0 epoch  10  loss 0.6748  acc 0.7103  acc(lane change) 0.546  val success 66/150  val score 0.5862  *
[     35s] r0 epoch  12  loss 0.6494  acc 0.7209  acc(lane change) 0.561  val success 70/150  val score 0.6040  *
[     42s] r0 epoch  14  loss 0.6305  acc 0.7279  acc(lane change) 0.617  val success 84/150  val score 0.6594  *
[     49s] r0 epoch  16  loss 0.6163  acc 0.7356  acc(lane change) 0.645  val success 82/150  val score 0.6493
[     56s] r0 epoch  18  loss 0.6027  acc 0.7401  acc(lane change) 0.636  val success 90/150  val score 0.6937  *
[     61s] r0 epoch  20  loss 0.5907  acc 0.7444  acc(lane change) 0.646  val success 84/150  val score 0.6570
[     68s] r0 epoch  22  loss 0.5798  acc 0.7525  acc(lane change) 0.621  val success 87/150  val score 0.6606
[     74s] r0 epoch  24  loss 0.5706  acc 0.7576  acc(lane change) 0.623  val success 88/150  val score 0.6682
[     79s] r0 epoch  26  loss 0.5608  acc 0.7629  acc(lane change) 0.656  val success 96/150  val score 0.6994  *
[     85s] r0 epoch  28  loss 0.5527  acc 0.7675  acc(lane change) 0.650  val success 95/150  val score 0.7068  *
[     90s] r0 epoch  30  loss 0.5442  acc 0.7675  acc(lane change) 0.612  val success 95/150  val score 0.6896
[     95s] r0 epoch  32  loss 0.5353  acc 0.7741  acc(lane change) 0.656  val success 96/150  val score 0.7092  *
[     99s] r0 epoch  34  loss 0.5277  acc 0.7793  acc(lane change) 0.640  val success 103/150  val score 0.7377  *
[    104s] r0 epoch  36  loss 0.5203  acc 0.7828  acc(lane change) 0.691  val success 107/150  val score 0.7624  *
[    109s] r0 epoch  38  loss 0.5143  acc 0.7862  acc(lane change) 0.677  val success 111/150  val score 0.7788  *
[    114s] r0 epoch  40  loss 0.5075  acc 0.7894  acc(lane change) 0.680  val success 107/150  val score 0.7660
[    119s] r0 epoch  42  loss 0.5016  acc 0.7933  acc(lane change) 0.691  val success 104/150  val score 0.7548
[    124s] r0 epoch  44  loss 0.4950  acc 0.7928  acc(lane change) 0.654  val success 104/150  val score 0.7479
[    129s] r0 epoch  46  loss 0.4894  acc 0.7983  acc(lane change) 0.667  val success 104/150  val score 0.7469
[    134s] r0 epoch  48  loss 0.4853  acc 0.8001  acc(lane change) 0.680  val success 108/150  val score 0.7627
[    140s] r0 epoch  50  loss 0.4790  acc 0.8023  acc(lane change) 0.679  val success 110/150  val score 0.7789
[    140s] r0 saturated: best val score 0.7788 at epoch 38
[    154s] round 0 val (policy + rule): seed 42 success 111/150 score 0.7788 by situation {'free': 0.907, 'jam': 0.719, 'accident': 0.746, 'cctv': 0.704, 'platoon': 0.818}; reference seeds 1/2 score 0.7953/0.7866; rule interventions per episode 39.98
[    165s] DAgger: student on 1350 training scenarios: success 880, mean score 0.7215 (expert 0.9916); relabel 625 scenarios
[    165s] DAgger: 5645 take-over points
[    903s] DAgger: random done, safe success at 3123/5645 points, mean best score 0.5920
[   1235s] DAgger: CEM 1: mean best score 0.5964
[   1576s] DAgger: CEM 2: mean best score 0.5971
[   1588s] DAgger: 3149/5645 take-over points with a safe success; planner beats the student there by +0.3413 on average; 62289 new rows; labels blocked by the rule 0
[   1588s] round 1: 243865 rows (3397 lane-change labels)
[   1593s] r1 epoch   2  loss 0.9480  acc 0.5898  acc(lane change) 0.029  val success 7/150  val score 0.3080  *
[   1598s] r1 epoch   4  loss 0.8461  acc 0.6273  acc(lane change) 0.258  val success 27/150  val score 0.3915  *
[   1603s] r1 epoch   6  loss 0.7818  acc 0.6599  acc(lane change) 0.321  val success 66/150  val score 0.5527  *
[   1608s] r1 epoch   8  loss 0.7391  acc 0.6802  acc(lane change) 0.306  val success 53/150  val score 0.4951
[   1610s] r1 epoch  10  loss 0.7075  acc 0.6940  acc(lane change) 0.439  val success 90/150  val score 0.6568  *
[   1612s] r1 epoch  12  loss 0.6853  acc 0.7061  acc(lane change) 0.440  val success 89/150  val score 0.6512
[   1614s] r1 epoch  14  loss 0.6657  acc 0.7144  acc(lane change) 0.431  val success 92/150  val score 0.6407
[   1616s] r1 epoch  16  loss 0.6486  acc 0.7216  acc(lane change) 0.448  val success 102/150  val score 0.7031  *
[   1619s] r1 epoch  18  loss 0.6338  acc 0.7308  acc(lane change) 0.436  val success 89/150  val score 0.6449
[   1621s] r1 epoch  20  loss 0.6205  acc 0.7330  acc(lane change) 0.423  val success 100/150  val score 0.6734
[   1623s] r1 epoch  22  loss 0.6059  acc 0.7446  acc(lane change) 0.468  val success 91/150  val score 0.6644
[   1625s] r1 epoch  24  loss 0.5958  acc 0.7511  acc(lane change) 0.460  val success 102/150  val score 0.7067  *
[   1627s] r1 epoch  26  loss 0.5845  acc 0.7537  acc(lane change) 0.490  val success 107/150  val score 0.7269  *
[   1629s] r1 epoch  28  loss 0.5738  acc 0.7601  acc(lane change) 0.485  val success 103/150  val score 0.7236
[   1631s] r1 epoch  30  loss 0.5635  acc 0.7658  acc(lane change) 0.508  val success 104/150  val score 0.7273  *
[   1633s] r1 epoch  32  loss 0.5546  acc 0.7697  acc(lane change) 0.482  val success 106/150  val score 0.7170
[   1635s] r1 epoch  34  loss 0.5451  acc 0.7735  acc(lane change) 0.474  val success 111/150  val score 0.7316  *
[   1640s] r1 epoch  36  loss 0.5370  acc 0.7786  acc(lane change) 0.523  val success 107/150  val score 0.7313
[   1645s] r1 epoch  38  loss 0.5292  acc 0.7800  acc(lane change) 0.488  val success 110/150  val score 0.7327  *
[   1647s] r1 epoch  40  loss 0.5218  acc 0.7864  acc(lane change) 0.529  val success 104/150  val score 0.7239
[   1652s] r1 epoch  42  loss 0.5149  acc 0.7902  acc(lane change) 0.515  val success 112/150  val score 0.7518  *
[   1657s] r1 epoch  44  loss 0.5074  acc 0.7933  acc(lane change) 0.523  val success 112/150  val score 0.7525  *
[   1660s] r1 epoch  46  loss 0.5004  acc 0.7956  acc(lane change) 0.527  val success 111/150  val score 0.7506
[   1663s] r1 epoch  48  loss 0.4943  acc 0.7988  acc(lane change) 0.562  val success 115/150  val score 0.7856  *
[   1667s] r1 epoch  50  loss 0.4889  acc 0.8006  acc(lane change) 0.494  val success 96/150  val score 0.6734
[   1669s] r1 epoch  52  loss 0.4833  acc 0.8027  acc(lane change) 0.550  val success 106/150  val score 0.7410
[   1671s] r1 epoch  54  loss 0.4770  acc 0.8072  acc(lane change) 0.540  val success 107/150  val score 0.7393
[   1674s] r1 epoch  56  loss 0.4717  acc 0.8103  acc(lane change) 0.536  val success 98/150  val score 0.7093
[   1678s] r1 epoch  58  loss 0.4672  acc 0.8124  acc(lane change) 0.526  val success 104/150  val score 0.7286
[   1683s] r1 epoch  60  loss 0.4633  acc 0.8130  acc(lane change) 0.546  val success 110/150  val score 0.7605
[   1683s] r1 saturated: best val score 0.7856 at epoch 48
[   1697s] round 1 val (policy + rule): seed 42 success 115/150 score 0.7856 by situation {'free': 0.995, 'jam': 0.775, 'accident': 0.698, 'cctv': 0.692, 'platoon': 0.767}; reference seeds 1/2 score 0.7680/0.7712; rule interventions per episode 19.31
[   1702s] DAgger: student on 1350 training scenarios: success 1006, mean score 0.7750 (expert 0.9916); relabel 611 scenarios
[   1702s] DAgger: 5353 take-over points
[   2300s] DAgger: random done, safe success at 4230/5353 points, mean best score 0.7250
[   2631s] DAgger: CEM 1: mean best score 0.7323
[   3055s] DAgger: CEM 2: mean best score 0.7345
[   3068s] DAgger: 4284/5353 take-over points with a safe success; planner beats the student there by +0.2505 on average; 84240 new rows; labels blocked by the rule 0
[   3068s] round 2: 328105 rows (4611 lane-change labels)
[   3073s] r2 epoch   2  loss 0.9195  acc 0.5976  acc(lane change) 0.033  val success 0/150  val score 0.3000  *
[   3076s] r2 epoch   4  loss 0.8224  acc 0.6379  acc(lane change) 0.185  val success 33/150  val score 0.4337  *
[   3083s] r2 epoch   6  loss 0.7713  acc 0.6614  acc(lane change) 0.209  val success 31/150  val score 0.4280
[   3094s] r2 epoch   8  loss 0.7356  acc 0.6773  acc(lane change) 0.293  val success 49/150  val score 0.5025  *
[   3098s] r2 epoch  10  loss 0.7100  acc 0.6920  acc(lane change) 0.308  val success 62/150  val score 0.5581  *
[   3103s] r2 epoch  12  loss 0.6884  acc 0.7026  acc(lane change) 0.321  val success 66/150  val score 0.5757  *
[   3110s] r2 epoch  14  loss 0.6711  acc 0.7117  acc(lane change) 0.328  val success 64/150  val score 0.5661
[   3116s] r2 epoch  16  loss 0.6542  acc 0.7204  acc(lane change) 0.345  val success 67/150  val score 0.5754
[   3120s] r2 epoch  18  loss 0.6391  acc 0.7277  acc(lane change) 0.401  val success 85/150  val score 0.6497  *
[   3123s] r2 epoch  20  loss 0.6265  acc 0.7356  acc(lane change) 0.390  val success 98/150  val score 0.7030  *
[   3126s] r2 epoch  22  loss 0.6134  acc 0.7420  acc(lane change) 0.404  val success 102/150  val score 0.7191  *
[   3131s] r2 epoch  24  loss 0.5999  acc 0.7475  acc(lane change) 0.411  val success 93/150  val score 0.6853
[   3136s] r2 epoch  26  loss 0.5891  acc 0.7542  acc(lane change) 0.425  val success 97/150  val score 0.6963
[   3146s] r2 epoch  28  loss 0.5794  acc 0.7585  acc(lane change) 0.422  val success 94/150  val score 0.6916
[   3151s] r2 epoch  30  loss 0.5691  acc 0.7648  acc(lane change) 0.426  val success 90/150  val score 0.6698
[   3157s] r2 epoch  32  loss 0.5602  acc 0.7657  acc(lane change) 0.399  val success 89/150  val score 0.6572
[   3162s] r2 epoch  34  loss 0.5500  acc 0.7739  acc(lane change) 0.444  val success 107/150  val score 0.7480  *
[   3167s] r2 epoch  36  loss 0.5424  acc 0.7771  acc(lane change) 0.408  val success 98/150  val score 0.6909
[   3173s] r2 epoch  38  loss 0.5338  acc 0.7816  acc(lane change) 0.439  val success 107/150  val score 0.7501  *
[   3178s] r2 epoch  40  loss 0.5268  acc 0.7859  acc(lane change) 0.459  val success 116/150  val score 0.7799  *
[   3183s] r2 epoch  42  loss 0.5196  acc 0.7859  acc(lane change) 0.418  val success 103/150  val score 0.7263
[   3188s] r2 epoch  44  loss 0.5128  acc 0.7884  acc(lane change) 0.461  val success 109/150  val score 0.7687
[   3193s] r2 epoch  46  loss 0.5064  acc 0.7947  acc(lane change) 0.430  val success 95/150  val score 0.7026
[   3199s] r2 epoch  48  loss 0.4996  acc 0.7977  acc(lane change) 0.455  val success 111/150  val score 0.7684
[   3204s] r2 epoch  50  loss 0.4936  acc 0.7949  acc(lane change) 0.454  val success 115/150  val score 0.7735
[   3210s] r2 epoch  52  loss 0.4876  acc 0.8020  acc(lane change) 0.452  val success 107/150  val score 0.7488
[   3210s] r2 saturated: best val score 0.7799 at epoch 40
[   3226s] round 2 val (policy + rule): seed 42 success 116/150 score 0.7799 by situation {'free': 0.968, 'jam': 0.845, 'accident': 0.669, 'cctv': 0.725, 'platoon': 0.693}; reference seeds 1/2 score 0.7836/0.7943; rule interventions per episode 28.96
[   3226s] round 2 did not improve validation (0.7799 <= 0.7856); stop
[   3226s] best: runs/bc_dagger/round1.pt (val score 0.7856) -> runs/bc_dagger/best.pt
```

</details>

## 부록 B. `compare_rounds.py` 출력 전문 (`runs/bc_dagger_compare.txt`)

<details>
<summary>펼치기</summary>

```text

=== A. validation 150, seed 42 (the seed used to pick epochs/rounds -> optimistic) ===
  round 0                      success   111.0/150 ( 74.0%)  score 0.7788  coll   2.0  danger  11.0  missed  29.0  timeout   2.0  rule/ep  40.0  lc/ep 1.81
  round 1                      success   115.0/150 ( 76.7%)  score 0.7856  coll   2.0  danger   3.0  missed  30.0  timeout   0.0  rule/ep  19.3  lc/ep 1.84
  round 2                      success   116.0/150 ( 77.3%)  score 0.7799  coll   2.0  danger   5.0  missed  23.0  timeout   4.0  rule/ep  29.0  lc/ep 1.90

=== B. validation 150, unseen traffic seeds 1-9 (mean per seed; not used for any choice) ===
  round 0                      success   111.4/150 ( 74.3%)  score 0.7866  coll   1.4  danger   8.7  missed  29.6  timeout   2.4  rule/ep  43.1  lc/ep 1.80
  round 1                      success   112.4/150 ( 75.0%)  score 0.7721  coll   2.4  danger   4.4  missed  30.7  timeout   0.3  rule/ep  20.8  lc/ep 1.84
  round 2                      success   118.2/150 ( 78.8%)  score 0.7924  coll   2.0  danger   4.8  missed  21.6  timeout   3.4  rule/ep  27.5  lc/ep 1.90
   per situation score:
     round 0: free 0.914  jam 0.726  accident 0.762  cctv 0.698  platoon 0.833
     round 1: free 0.971  jam 0.735  accident 0.689  cctv 0.720  platoon 0.745
     round 2: free 0.969  jam 0.855  accident 0.691  cctv 0.745  platoon 0.702
   per-seed mean score (spread):
     round 0: 0.795 0.787 0.765 0.781 0.784 0.801 0.784 0.793 0.790   min 0.765 max 0.801
     round 1: 0.768 0.771 0.779 0.754 0.772 0.772 0.788 0.760 0.785   min 0.754 max 0.788
     round 2: 0.784 0.794 0.776 0.807 0.788 0.810 0.783 0.786 0.804   min 0.776 max 0.810

   paired difference over the 150 val scenarios (seeds 1-9 averaged per scenario), bootstrap 95% CI:
     round 1 - round 0  score    -0.0145  [-0.0607, +0.0311]
     round 1 - round 0  success  +0.0067  [-0.0556, +0.0696]
     round 2 - round 1  score    +0.0203  [-0.0170, +0.0570]
     round 2 - round 1  success  +0.0385  [-0.0215, +0.0970]
     round 2 - round 0  score    +0.0058  [-0.0466, +0.0566]
     round 2 - round 0  success  +0.0452  [-0.0274, +0.1185]

=== C. 1,350 training scenarios (in-sample: expert + DAgger labels came from these at seed 42) ===
  round 0 seed 42              success   880.0/1350 ( 65.2%)  score 0.7215  coll  48.0  danger  97.0  missed 347.0  timeout  23.0  rule/ep  51.6  lc/ep 1.74
  round 0 seed 1               success   871.0/1350 ( 64.5%)  score 0.7185  coll  42.0  danger  86.0  missed 365.0  timeout  26.0  rule/ep  55.4  lc/ep 1.74
  round 0 seed 2               success   889.0/1350 ( 65.9%)  score 0.7256  coll  49.0  danger  97.0  missed 338.0  timeout  26.0  rule/ep  53.0  lc/ep 1.75
  round 1 seed 42              success  1006.0/1350 ( 74.5%)  score 0.7750  coll  30.0  danger  39.0  missed 290.0  timeout   3.0  rule/ep  23.5  lc/ep 1.85
  round 1 seed 1               success  1000.0/1350 ( 74.1%)  score 0.7725  coll  25.0  danger  39.0  missed 298.0  timeout   7.0  rule/ep  25.5  lc/ep 1.85
  round 1 seed 2               success  1014.0/1350 ( 75.1%)  score 0.7795  coll  27.0  danger  39.0  missed 285.0  timeout   3.0  rule/ep  22.5  lc/ep 1.85
  round 2 seed 42              success  1064.0/1350 ( 78.8%)  score 0.7872  coll  26.0  danger  26.0  missed 208.0  timeout  32.0  rule/ep  33.0  lc/ep 1.88
  round 2 seed 1               success  1073.0/1350 ( 79.5%)  score 0.7877  coll  28.0  danger  23.0  missed 201.0  timeout  30.0  rule/ep  32.2  lc/ep 1.87
  round 2 seed 2               success  1067.0/1350 ( 79.0%)  score 0.7863  coll  29.0  danger  23.0  missed 205.0  timeout  28.0  rule/ep  30.8  lc/ep 1.88

=== D. validation 150, SAMPLED actions under the rule (how PPO's roll-outs start), seeds 1-9 ===
  round 0                      success   114.0/150 ( 76.0%)  score 0.7916  coll   3.3  danger   5.6  missed  27.6  timeout   1.1  rule/ep   0.0  lc/ep 1.91
  round 1                      success   130.4/150 ( 87.0%)  score 0.8633  coll   3.1  danger   4.7  missed  12.9  timeout   0.9  rule/ep   0.0  lc/ep 1.96
  round 2                      success   139.1/150 ( 92.7%)  score 0.8924  coll   2.6  danger   5.6  missed   3.9  timeout   0.7  rule/ep   0.0  lc/ep 1.99
```

</details>

## 부록 C. PPO 학습 시나리오 평가 전체 (`runs/ppo_bc_dagger_r2.log.json`의 `eval`)

10번 반복마다 학습 시나리오 1,500개, 주행 seed 0, 안전 규칙 켬, argmax로 평가한 값입니다. 개수는 비율 × 1,500입니다.
반복마다 찍힌 화면 출력 전체(675줄)는 `gostop_v3/runs/ppo_bc_dagger_r2.txt`에 있습니다.

<details>
<summary>펼치기 (61줄)</summary>

| 반복 | 누적 step | 성공 | 점수 | 충돌 | 위험 변경 | 출구 놓침 | 시간 효율 |
|---|---|---|---|---|---|---|---|
| 10 | 0.33M | 1,168 | 0.783 | 27 | 36 | 235 | 0.685 |
| 20 | 0.66M | 1,168 | 0.783 | 27 | 36 | 235 | 0.685 |
| 30 | 0.98M | 764 | 0.637 | 43 | 25 | 668 | 0.502 |
| 40 | 1.31M | 867 | 0.689 | 37 | 18 | 580 | 0.573 |
| 50 | 1.64M | 1,015 | 0.757 | 40 | 29 | 411 | 0.678 |
| 60 | 1.97M | 1,064 | 0.781 | 21 | 26 | 377 | 0.703 |
| 70 | 2.29M | 1,150 | 0.821 | 16 | 27 | 284 | 0.762 |
| 80 | 2.62M | 1,151 | 0.818 | 18 | 31 | 295 | 0.758 |
| 90 | 2.95M | 1,166 | 0.822 | 14 | 54 | 266 | 0.774 |
| 100 | 3.28M | 1,194 | 0.837 | 18 | 33 | 249 | 0.786 |
| 110 | 3.60M | 1,145 | 0.807 | 31 | 50 | 274 | 0.757 |
| 120 | 3.93M | 1,175 | 0.825 | 31 | 46 | 243 | 0.783 |
| 130 | 4.26M | 1,219 | 0.844 | 16 | 48 | 211 | 0.804 |
| 140 | 4.59M | 1,215 | 0.844 | 16 | 40 | 216 | 0.799 |
| 150 | 4.92M | 1,245 | 0.858 | 10 | 50 | 195 | 0.822 |
| 160 | 5.24M | 1,274 | 0.870 | 10 | 37 | 174 | 0.832 |
| 170 | 5.57M | 1,276 | 0.871 | 11 | 33 | 154 | 0.830 |
| 180 | 5.90M | 1,313 | 0.888 | 11 | 30 | 124 | 0.852 |
| 190 | 6.23M | 1,294 | 0.881 | 15 | 39 | 132 | 0.849 |
| 200 | 6.55M | 1,311 | 0.888 | 14 | 27 | 122 | 0.854 |
| 210 | 6.88M | 1,305 | 0.886 | 16 | 23 | 132 | 0.849 |
| 220 | 7.21M | 1,341 | 0.900 | 11 | 25 | 102 | 0.865 |
| 230 | 7.54M | 1,349 | 0.896 | 10 | 31 | 111 | 0.859 |
| 240 | 7.86M | 1,332 | 0.888 | 16 | 23 | 129 | 0.843 |
| 250 | 8.19M | 1,323 | 0.887 | 18 | 19 | 139 | 0.841 |
| 260 | 8.52M | 1,372 | 0.908 | 9 | 21 | 97 | 0.867 |
| 270 | 8.85M | 1,378 | 0.912 | 10 | 17 | 96 | 0.869 |
| 280 | 9.18M | 1,355 | 0.905 | 12 | 18 | 116 | 0.865 |
| 290 | 9.50M | 1,367 | 0.908 | 15 | 17 | 96 | 0.868 |
| 300 | 9.83M | 1,365 | 0.905 | 13 | 13 | 101 | 0.859 |
| 310 | 10.16M | 1,395 | 0.922 | 16 | 16 | 67 | 0.890 |
| 320 | 10.49M | 1,394 | 0.923 | 15 | 18 | 70 | 0.891 |
| 330 | 10.81M | 1,393 | 0.920 | 14 | 24 | 65 | 0.891 |
| 340 | 11.14M | 1,395 | 0.925 | 11 | 17 | 74 | 0.894 |
| 350 | 11.47M | 1,411 | 0.931 | 10 | 8 | 64 | 0.896 |
| 360 | 11.80M | 1,368 | 0.915 | 11 | 15 | 94 | 0.883 |
| 370 | 12.12M | 1,393 | 0.923 | 8 | 13 | 79 | 0.887 |
| 380 | 12.45M | 1,413 | 0.929 | 8 | 14 | 56 | 0.894 |
| 390 | 12.78M | 1,406 | 0.924 | 14 | 26 | 51 | 0.898 |
| 400 | 13.11M | 1,404 | 0.924 | 9 | 23 | 56 | 0.894 |
| 410 | 13.43M | 1,406 | 0.925 | 9 | 17 | 49 | 0.892 |
| 420 | 13.76M | 1,420 | 0.934 | 9 | 14 | 38 | 0.901 |
| 430 | 14.09M | 1,398 | 0.922 | 12 | 17 | 61 | 0.889 |
| 440 | 14.42M | 1,400 | 0.921 | 10 | 15 | 64 | 0.884 |
| 450 | 14.75M | 1,405 | 0.928 | 10 | 14 | 59 | 0.896 |
| 460 | 15.07M | 1,404 | 0.924 | 13 | 14 | 56 | 0.890 |
| 470 | 15.40M | 1,425 | 0.935 | 14 | 9 | 42 | 0.901 |
| 480 | 15.73M | 1,418 | 0.933 | 8 | 20 | 49 | 0.905 |
| 490 | 16.06M | 1,417 | 0.931 | 15 | 12 | 49 | 0.899 |
| 500 | 16.38M | 1,414 | 0.928 | 13 | 19 | 49 | 0.896 |
| 510 | 16.71M | 1,376 | 0.912 | 17 | 25 | 76 | 0.885 |
| 520 | 17.04M | 1,420 | 0.932 | 10 | 20 | 45 | 0.902 |
| 530 | 17.37M | 1,429 | 0.936 | 10 | 20 | 38 | 0.908 |
| 540 | 17.69M | 1,427 | 0.937 | 12 | 16 | 44 | 0.908 |
| 550 | 18.02M | 1,420 | 0.933 | 14 | 17 | 45 | 0.903 |
| 560 | 18.35M | 1,422 | 0.934 | 15 | 19 | 42 | 0.906 |
| 570 | 18.68M | 1,430 | 0.933 | 27 | 12 | 31 | 0.903 |
| 580 | 19.01M | 1,441 | 0.942 | 11 | 12 | 34 | 0.911 |
| 590 | 19.33M | 1,443 | 0.943 | 10 | 12 | 32 | 0.911 |
| 600 | 19.66M | 1,440 | 0.941 | 12 | 16 | 32 | 0.911 |
| 610 | 19.99M | 1,441 | 0.941 | 12 | 15 | 32 | 0.911 |

</details>

## 부록 D. gate 원본 표 (`runs/comparison.csv`, `runs/comparison_by_type.csv`)

<details>
<summary>펼치기</summary>

전체 (test 500개, `_n`은 시나리오 수, `hard_brake`는 감속 ≤ −3 m/s²로 보낸 초, `score_ci`는 bootstrap 95% 구간):

```text
policy,subset,n,success_n,at_fault_n,collision_n,danger_n,violation_n,reached_n,missed_n,timeout_n,score,time_eff,t_exit,progress,hard_brake,n_lc,car_lc,score_ci
never_change,test,500,0,0,0,0,0,0,500,0,0.3,0.0,nan,0.9933,0.42,0.0,1.4,"[0.300, 0.300]"
current_gap,test,500,217,65,65,86,12,245,184,6,0.5447,0.4694,14.29,0.9218,3.17,1.49,1.6,"[0.509, 0.580]"
projected_gap,test,500,131,4,4,2,8,131,362,3,0.469,0.2457,14.31,0.9887,1.81,0.92,1.6,"[0.442, 0.496]"
gap_seeker,test,500,310,2,2,2,13,317,144,37,0.6939,0.5655,15.99,0.959,3.74,1.59,2.5,"[0.665, 0.723]"
ppo_bc_dagger_r2,test,500,472,3,3,11,0,481,15,1,0.924,0.8941,14.31,0.9962,4.0,2.0,1.8,"[0.907, 0.940]"
ppo_bc_dagger_r2_norule,test,500,166,261,261,261,0,239,0,0,0.361,0.4769,12.03,0.765,2.63,1.88,1.4,"[0.322, 0.401]"
```

상황별 (대조군과 후보만):

```text
policy,subset,n,success_n,at_fault_n,collision_n,danger_n,violation_n,reached_n,missed_n,timeout_n,score,time_eff,t_exit,progress,hard_brake,n_lc,car_lc,score_ci
current_gap,test:free,100,79,0,0,0,0,79,21,0,0.8515,0.7871,11.61,0.9986,1.38,1.89,0.7,"[0.795, 0.907]"
current_gap,test:jam,100,37,8,8,18,0,45,47,0,0.5157,0.4399,19.48,0.9656,6.01,1.31,2.8,"[0.442, 0.590]"
current_gap,test:accident,100,19,46,46,47,0,27,21,6,0.2717,0.2286,15.7,0.6994,3.13,1.56,3.2,"[0.208, 0.340]"
current_gap,test:cctv,100,42,0,0,0,12,45,55,0,0.5645,0.4399,12.98,0.9961,2.59,1.36,0.8,"[0.494, 0.638]"
current_gap,test:platoon,100,40,11,11,21,0,49,40,0,0.5201,0.4516,14.27,0.9494,2.75,1.35,0.8,"[0.449, 0.595]"
ppo_bc_dagger_r2,test:free,100,97,0,0,0,0,97,3,0,0.979,0.97,9.94,0.9998,1.16,1.99,0.7,"[0.951, 1.000]"
ppo_bc_dagger_r2,test:jam,100,93,0,0,7,0,100,0,0,0.9242,0.9486,19.29,1.0,6.62,2.0,3.1,"[0.881, 0.962]"
ppo_bc_dagger_r2,test:accident,100,91,1,1,2,0,93,5,1,0.8328,0.7306,16.79,0.9892,5.35,2.04,3.5,"[0.789, 0.873]"
ppo_bc_dagger_r2,test:cctv,100,96,0,0,1,0,96,4,0,0.9666,0.954,11.55,0.9996,3.2,1.97,0.8,"[0.932, 0.992]"
ppo_bc_dagger_r2,test:platoon,100,95,2,2,1,0,95,3,0,0.9175,0.8671,13.9,0.9926,3.66,2.0,0.9,"[0.877, 0.952]"
```

</details>
