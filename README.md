# GoStop V3: 정답 궤적 → BC + DAgger → PPO

**결과 요약: [RESULTS.md](RESULTS.md)**

3차로 도로의 1차로에서 출발해 200 m 전에 출구 차로(3차로)로 옮겨 가는 정책을 학습합니다. 시뮬레이터와 시나리오 설명은
`gostop_v3/README.md`와 `gostop_v3/docs/`에 있습니다. 모든 명령은 `gostop_v3/` 안에서 실행합니다.

**설계 문서.** 보고서가 [D1]로 인용하는 design review판은 [`gostop_v3/docs/GoStop_V3_Design_Doc_2p_r2.pdf`](gostop_v3/docs/GoStop_V3_Design_Doc_2p_r2.pdf)(2026-11-11)입니다. gate 기준, 대조군 수치(성공 217/500, 점수 0.5447), 시나리오 목록과 평가기는 이 판에서 고정했습니다. 같은 폴더의 `GoStop_V3_Design_Doc.pdf`는 하루 전(11-10) 초안입니다. 그 뒤 AI 검토를 반영해 위험 계수를 0.5에서 0.2로 낮추고, CCTV 위반 판정을 '차선 변경을 시작한 위치'에서 '차선을 넘은 위치'로 바꾼 다음 대조군을 다시 측정했기 때문에, 초안의 수치(성공 219, 점수 0.5569 등)는 최종 기준이 아닙니다.

## 설치

```bash
git clone https://github.com/BiGmacchoi/autonomous_driving_snu26
cd autonomous_driving_snu26
pip install -r requirements.txt        # CUDA용 torch는 https://pytorch.org 의 설치 명령을 따르세요
cd gostop_v3
python -m pytest -q gostop3/tests      # 테스트 27개 (시뮬레이터, 안전 규칙 3개, critic warm-up)
```

확인한 환경: Python 3.12, torch 2.7.1+cu118, numpy 1.26, RTX 3090 Ti.

## 보고서 결과 재현 (명령 하나, 학습 없음)

```bash
pip install -r requirements-lock.txt   # 최종 정책을 학습·평가한 환경의 정확한 버전 (Python 3.11.17, torch 2.7.1+cu128)
bash reproduce.sh                      # 다른 Python을 쓰려면 PY=/경로/python bash reproduce.sh
```

`reproduce.sh`는 커밋된 가중치(`gostop_v3/runs/*.pt`)로 평가만 다시 해서 보고서의 표와 GIF를 만듭니다.

| 단계 | 명령 (`gostop_v3/` 안) | 보고서 |
|---|---|---|
| 1 | `python -m pytest -q gostop3/tests` | 시뮬레이터·안전 규칙 테스트 |
| 2 | `python lab.py compare --model runs/ppo_bc_dagger_r2.pt` → `runs/comparison.json` | 표 2 (gate) |
| 3 | `python reproduce_tables.py` → `runs/comparison_baselines*`, `runs/nomask_test*` | 표 3, 그림 3 |
| 4 | `python analyze_failures.py --model runs/ppo_bc_dagger_r2.pt` (+ GRPO) | 표 4, 3.2절 |
| 5 | `python analyze_causes.py --model runs/ppo_bc_dagger_r2.pt` | 4.2–4.4절 |
| 6 | `python make_gate_gifs.py` → `runs/gate_gifs/` | GIF |
| 7 | `python ../report/make_figures.py`, `python ../report/make_case_figures.py` → `report/assets/` | 그림 3–6 |
| 8 | `python check_repro.py --snapshot <커밋된 결과 사본>` | 표를 출력하고 커밋된 결과와 시나리오별로 비교 |

마지막 단계가 `REPRODUCED`를 출력하면 다시 만든 표가 커밋된 결과와 같습니다(다르면 종료 코드 1).

## 학습 순서

공통: 정답 궤적과 DAgger 라벨은 주변 차량 seed **42**로 고정하고, PPO는 에피소드마다 새 무작위로 학습합니다. 안전 규칙(마스크)은 BC·DAgger·PPO·평가 모두 켭니다.

### 1. BC + DAgger

```bash
python bc_dagger.py                    # → runs/bc_dagger/best.pt
```

- 데이터: `data/expert_train_seed42_best3.npz`. 학습 시나리오 1,500개마다 세 팀원의 정답 궤적 중 최고를 고른 것입니다.
  1,500개 모두 안전 성공, 평균 점수 0.9918, 202,050행입니다. 아래 "정답 궤적"을 참고하세요.
- 분할: 상황별 30개씩 150개를 검증용으로 빼고, 1,350개로 학습합니다. 시나리오 단위로 나누며, 목록은 `runs/bc_dagger/split.json`에 저장됩니다.
- BC: 마스크를 씌운 logits로 cross-entropy를 계산합니다. 2 epoch마다 검증 150개를 실제로 주행(정책 + 안전 규칙, greedy, seed 42)하고,
  점수가 6번 연속 오르지 않으면 멈춥니다(saturate). 가장 좋았던 체크포인트를 씁니다.
- DAgger(최대 3라운드):
  1. 정책으로 학습 시나리오 1,350개를 주행합니다.
  2. 정답보다 0.005 넘게 낮거나 실패한 시나리오에서는 2초마다 정책의 상태를 플래너가 이어받습니다. 같은 seed에서 정책의 행동을 그대로 다시 재생하면 그 상태가 정확히 재현됩니다.
  3. 플래너가 거기서부터 최선의 궤적을 탐색하고, 그 궤적의 처음 2초를 데이터에 추가합니다.
  4. 누적 데이터로 정책을 처음부터 다시 학습합니다.
  5. 검증 점수가 오르지 않는 라운드가 나오면 멈춥니다.
- 결과: `runs/bc_dagger/`에 `log.txt`, `summary.json`, `round*.pt`, `dagger_round*.npz`, `best.pt`가 생깁니다.
- 예상 시간(GPU 한 장): BC 한 번에 몇 분, DAgger 탐색은 라운드당 수십 분입니다.
- 주요 옵션: `--rounds`, `--patience`, `--eval-every`, `--hidden 256 --layers 2`, `--every 20 --seg 20`,
  `--n-random 64 --cem-rounds 2 --cem-new 48`. GPU 메모리가 부족하면 `--chunk 15000`으로 줄이세요.

### 2. PPO (BC 정책으로 초기화)

```bash
python lab.py ppo --init runs/bc_dagger/round2.pt --mask-train --seed 0 \
    --critic-warmup 20 --lr 1e-4 --steps 20e6 --out runs/ppo_bc_dagger_r2.pt
```

- 커밋된 최종 정책 `runs/ppo_bc_dagger_r2.pt`를 만든 명령입니다(`readme_train.md` 4절).
- `--init runs/bc_dagger/round2.pt`: `best.pt`(= round 1)가 아니라 round 2에서 시작합니다. round 1은 검증 150개를 seed 42 하나로 잰 점수로만 앞섰고,
  새 seed 1–9, 학습 1,350개, 확률적 행동 주행에서는 round 2가 가장 좋았습니다(`readme_train.md` 1절).
- `--fixed-draws`를 빼서 에피소드마다 새로운 주변 차량 무작위로 학습합니다. `--fixed-draws --seed 42`를 주면 정답 궤적과 같은 seed 42 세계에서 학습합니다.
- `--mask-train`: 안전 규칙이 허용한 행동 중에서만 샘플링합니다.
- `--critic-warmup N`: 처음 N번은 critic만 학습합니다(actor 고정). BC로 만든 정책이 critic이 없는 상태에서 무너지지 않게 하려는 것입니다.
- `--lr`를 낮게 두는 이유도 같습니다. 학습 곡선은 `runs/ppo_bc_dagger_r2_learning.png`에 저장됩니다.

### 3. 평가 (gate, 한 번만)

```bash
python lab.py compare --model runs/ppo_bc_dagger_r2.pt
```

## 정답 궤적 (`data/expert_train_seed42_best3.npz`)

| 상황 | 성공 | 평균 점수 | 최저 | 0.99 이상 |
|---|---|---|---|---|
| A 원활 | 300/300 | 1.0000 | 1.000 | 300 |
| B 정체 | 300/300 | 0.9947 | 0.847 | 272 |
| C 사고 차로 | 300/300 | 0.9807 | 0.799 | 203 |
| D 단속 구간 | 300/300 | 0.9983 | 0.939 | 283 |
| E 저속 군집 | 300/300 | 0.9853 | 0.882 | 187 |
| 전체 | 1500/1500 | 0.9918 | 0.799 | 1245 |

- 출처: 팀원 A 1,389개, 플래너(`plan_expert.py` + `plan_refine.py`) 93개, 팀원 B 18개.
- 고르는 순서: 안전 성공 → 점수 → 출구에 더 일찍 도착 → 차로 변경이 적은 것.
- 시나리오별 비교: `runs/expert_train_seed42_best3.xlsx` / `.csv`.
- 검증: 저장된 행동을 seed 42에서 그대로 재생하면 1,500개 모두 같은 점수가 나옵니다(최대 차이 5e-5, 저장 반올림).
  관측 202,050행도 시뮬레이터 관측과 같습니다(최대 차이 1.4e-6). 충돌·위험 차로 변경·단속 위반, 그리고 안전 규칙이 막는 라벨은 모두 0개입니다.
- 배열: `obs` (N, 32) float32, `act` (N,) int8, `scen` (N,) 시나리오 번호, `step` (N,), `tokens` (1500,), `stype`, `kept`,
  `source` (1500,), `score` (1500,), `seed`.
  - 시나리오 번호는 `data/split.json`의 train 토큰을 이름순으로 정렬한 순서입니다(`load_subset(..., "train")`).
  - 행동 번호 = 차로×3 + 가속입니다. 차로는 유지/오른쪽/왼쪽, 가속은 −3/0/+1.5 m/s²입니다.

## 파일

| 파일 | 내용 |
|---|---|
| `bc_dagger.py` | BC + DAgger (1단계) |
| `lab.py ppo` | PPO (2단계). `--fixed-draws`를 추가했습니다 |
| `gostop3/planner.py` | 규칙 기반 운전자(숫자 7개) + 탐색. 정답 궤적 생성과 DAgger의 이어받기에 씁니다 |
| `gostop3/safety.py` | 안전 규칙(마스크) |
| `plan_expert.py`, `plan_refine.py` | 플래너 정답 궤적 생성 (`runs/planner_train_seed42*.csv`) |
| `select_best_expert.py`, `verify_best3.py` | 세 팀 결과에서 시나리오별 최고 선택, 재생 검증 (팀원 결과 폴더가 필요) |
| `export_expert_xlsx.py`, `make_expert_gifs.py`, `gostop3/render_pretty.py` | 엑셀 내보내기, 실제 비율 애니메이션 |
| `lab.py compare`, `reproduce_tables.py` | 평가 500개에서 규칙 정책과 학습된 정책 비교 (표 2, 표 3) |
| `analyze_failures.py`, `analyze_causes.py` | 실패 분류와 원인 검증 (표 4, 4절) |
| `make_gate_gifs.py`, `../report/make_*.py` | GIF와 보고서 그림 |
| `check_repro.py`, `../reproduce.sh` | 보고서 표 출력, 커밋된 결과와 비교 / 전체 재현 |

패키지 `gostop3/`: `env.py` 시뮬레이터, `obs.py` 관측 32개, `safety.py` 안전 규칙, `policies.py` 규칙 정책, `ppo.py`·`grpo.py`·`bc.py` 학습,
`rollout.py` 평가, `planner.py` 정답 궤적 탐색, `synth.py`·`data.py` 시나리오 생성과 분할, `tests/` 테스트.

## 비교 실험 (baseline / ablation)

모든 RL은 학습 1,500개, 20M 스텝, 매 에피소드 새로운 주변 차량 무작위(`fresh_draws`), 학습 seed 0으로 돌립니다.
평가는 테스트 500개, seed 0(`lab.py compare`와 같음)입니다.

| 정책 | 명령 | GPU 메모리 / 시간 |
|---|---|---|
| ours: BC+DAgger → PPO | (완료) `runs/ppo_bc_dagger_r2.pt`, 초기값 `runs/bc_dagger/round2.pt` | – |
| BC+DAgger만 (RL 없음) | `python analyze_failures.py --model runs/bc_dagger/round2.pt` | 0.4 GB / 1분 |
| PPO만 (BC 없음) | `python lab.py ppo --mask-train --hidden 256 --layers 2 --lr 3e-4 --steps 20e6 --out runs/ppo_scratch_h256.pt` | 0.6 GB / 약 30분 |
| GRPO (BC+DAgger에서 시작) | `python lab.py grpo --init runs/bc_dagger/round2.pt --mask-train --steps 20e6 --out runs/grpo_bc_dagger.pt` | 0.6 GB / 약 30분 |
| ours, 마스크 없이 학습 | 아래 두 줄 | 수 GB / 1~2시간 |

- PPO만(BC 없음)은 학습률 3e-4를 쓰고 critic 워밍업을 뺐습니다. ours의 1e-4와 워밍업은 BC로 만든 정책을 조금씩 고치는 용도라서, 빈 정책에서 시작하는 학습에는 맞지 않습니다.
- GRPO에는 critic이 없습니다. 같은 시나리오와 같은 주변 차량 무작위로 8번 주행한 에피소드끼리 보상을 상대 비교합니다. 기준 정책(BC)과의 KL 계수는 0.01입니다(`gostop3/grpo.py`).

마스크 없이 학습 (BC, DAgger, PPO 모두 마스크 끔, 평가도 마스크 없이 `_norule` 행을 봄):
```bash
python bc_dagger.py --no-mask --out runs/bc_dagger_nomask          # GPU 메모리가 부족하면 --chunk 10000
python lab.py ppo --init runs/bc_dagger_nomask/last.pt --critic-warmup 20 --lr 1e-4 --steps 20e6 --out runs/ppo_bc_dagger_nomask.pt
```
- `--mask-train`을 붙이지 않습니다. ours의 초기값이 마지막 라운드(`round2`)였으므로, 여기서도 마지막 라운드(`last.pt`)에서 시작합니다.

평가와 실패 분석:
```bash
python lab.py compare --model runs/<모델>.pt     # 규칙 정책과 함께 비교표 (runs/comparison*.csv)
python analyze_failures.py --model runs/<모델>.pt [--norule] [--gifs]   # 실패 원인 분류 runs/failures_<모델>.md
```
