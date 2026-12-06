# GoStop V3 — 3차로 도로에서 출구 차로(3차로)로 옮겨 가는 플래너 (최종 과제)

1차로(가장 왼쪽)에서 출발해 x = 200 m 전에 3차로에 자리 잡아야 합니다. 200 m부터 도로가 본선 2차로 + 분리된
우측 1차로로 바뀌어 더는 옮길 수 없습니다. 상황 다섯 개는 팀에서 확정했습니다(2026-11-10):
(A) 원활, (B) 정체 — 정체 차량이 각각 1/3 확률로 이탈·양보·경쟁 유형, (C) 2차로 또는 3차로 일부 구간이 사고 정차 차량으로 막힘(뒤에서
다시 열림), (D) 단속 구간 — 출구 앞 일정 구간 차로 변경 금지, 자차는 인지 지점에서야 알게 됨, (E) 2차로를 길게 점유한 저속
군집(움직이는 막힌 구간). 구조는 V2(`../gostop_v2`)를 확장했습니다.

| 경로 | 역할 |
|---|---|
| `gostop3/config.py` | 도로·차량·행동·순항 제어기·주변 차량 모델(IDM + 차로 변경 + 정체 운전자 유형)·단속 구간·보상·판정 상수 |
| `gostop3/synth.py` | 시나리오 생성(A–E)과 범위 상수, 층화 분할 (상황당 학습 300 / 평가 100) |
| `gostop3/env.py` | 벡터화 폐루프 환경: 운전자 유형 반응, 유한 사고 구간, 단속 구간·인지·위반, 곱셈식 점수 |
| `gostop3/obs.py` | 32차원 관측 (자차, 출구 지점 거리, 마감 인지 여부·거리, 좌·현재·우 차로 앞뒤 차량) |
| `gostop3/policies.py` | 대조군 `current_gap`(V2와 같음), 참고 `projected_gap`, `gap_seeker`, `never_change` |
| `gostop3/rollout.py`, `ppo.py`, `bc.py`, `viz.py` | 에피소드 실행, PPO, 행동 모방, 그림·GIF |
| `lab.py` | 실행기 (`check / prepare / figures / evaluate / failure-gifs / video / bc / ppo / compare`) |
| `docs/build_settings.py` | 팀원용 한글 설정 PDF `docs/GoStop_V3_Settings.pdf` |
| `docs/build_doc.py` | 영문 설계 문서 초안 `docs/GoStop_V3_Design_Doc.pdf` (11-10, 교수님 예시 문서 형식, 대조군 수치 자동 삽입) |
| `docs/GoStop_V3_Design_Doc_2p_r2.pdf` | design review 최종판 (11-11). gate 기준과 대조군 수치는 이 판이 기준이며, 최종 보고서의 [D1] |

```bash
conda activate tau0
python lab.py check            # 테스트 20개 (주변 차량끼리 겹치지 않음, 분리대 포함)
python lab.py prepare          # 시나리오 2,000개 (seed 15500512) + 학습 1,500 / 평가 500 분할
python lab.py figures          # 상황 그림(한/영) + 속도·행동 분포 그림, docs/dist_stats.json
python lab.py evaluate         # 대조군과 참고 규칙을 평가 500개에서 측정 → runs/eval_rules_test*.csv
python docs/build_settings.py  # 한글 설정 PDF
python docs/build_doc.py       # 영문 설계 문서
```

학습 플래너(`lab.py ppo`, `lab.py compare`)는 학습 단계에서 실행합니다. 아직 실행하지 않았습니다.
