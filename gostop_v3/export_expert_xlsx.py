"""Export the expert trajectories (per-scenario scores + per-step actions/states) to one Excel file
so team members can compare their own runs scenario by scenario.

    python export_expert_xlsx.py --data seed42_refined --seed 42
"""
import argparse
import csv

import numpy as np
import torch
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill

from gostop3.config import SimConfig
from gostop3.data import load_subset, read_split
from gostop3.env import VecEnv
from gostop3.synth import TYPES

KO = {"free": "A 원활", "jam": "B 정체", "accident": "C 사고 차로", "cctv": "D 단속 구간", "platoon": "E 저속 군집"}
LANE = ("유지", "오른쪽", "왼쪽")
SPD = ("감속", "유지", "가속")
ACC = (-3.0, 0.0, 1.5)
ACT_NAME = [f"{LANE[a // 3]}·{SPD[a % 3]}" for a in range(9)]
SHORT = [f"{'KRL'[a // 3]}{'-0+'[a % 3]}" for a in range(9)]   # K/R/L lane, -/0/+ speed
FONT = "Arial"
HEAD = Font(name=FONT, bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor="305496")
INPUT_FILL = PatternFill("solid", fgColor="FFFF00")
BODY = Font(name=FONT)


def rle(seq):
    out, i = [], 0
    while i < len(seq):
        j = i
        while j < len(seq) and seq[j] == seq[i]:
            j += 1
        out.append(f"{SHORT[seq[i]]}×{j - i}")
        i = j
    return " ".join(out)


def replay(bank, cfg, seed, acts):
    """Open-loop replay of every scenario's action sequence; returns per-scenario (T, 5) arrays of
    ego x, y, v, committed lane, lane-change-active."""
    S = len(acts)
    T = max(len(a) for a in acts)
    A = np.zeros((S, T), np.int64)
    for i, a in enumerate(acts):
        A[i, :len(a)] = a
    env = VecEnv(bank, cfg, num_envs=S, scenario_ids=np.arange(S), auto_reset=False, seed=seed)
    env.reset(np.arange(S))
    At = torch.as_tensor(A, device=bank.v0.device)
    st = np.zeros((S, T, 5), np.float32)
    score = np.full(S, np.nan, np.float32)
    for t in range(T + 1):
        if not bool(env.alive.any()):
            break
        if t < T:
            st[:, t] = torch.stack([env.x, env.y, env.v, env.lane.float(), env.lc_active.float()], -1).cpu().numpy()
        _, _, _, info = env.step(At[:, min(t, T - 1)])
        if "episode" in info:
            ep = info["episode"]
            score[ep["env_index"].cpu().numpy()] = ep["score"].cpu().numpy()
    return [st[i, :len(acts[i])] for i in range(S)], score


def header(ws, names, widths=None):
    cells = []
    for n in names:
        c = WriteOnlyCell(ws, value=n)
        c.font, c.fill = HEAD, HEAD_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cells.append(c)
    ws.append(cells)
    if widths:
        from openpyxl.utils import get_column_letter
        for i, w in enumerate(widths):
            ws.column_dimensions[get_column_letter(i + 1)].width = w


def cell(ws, v, fmt=None, fill=None):
    c = WriteOnlyCell(ws, value=v)
    c.font = BODY
    if fmt:
        c.number_format = fmt
    if fill:
        c.fill = fill
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="seed42_refined")
    ap.add_argument("--first", default="seed42")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = args.out or f"runs/expert_train_{args.data}.xlsx"
    cfg = SimConfig()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = load_subset("data", read_split("data/split.json"), "train", device=dev)
    S = bank.S
    z = np.load(f"data/expert_train_{args.data}.npz")
    rows = list(csv.DictReader(open(f"runs/planner_train_{args.data}.csv")))
    first = {r["token"]: r for r in csv.DictReader(open(f"runs/planner_train_{args.first}.csv"))}
    assert len(rows) == S and all(rows[i]["token"] == bank.tokens[i] for i in range(S))
    acts = []
    for s in range(S):
        m = z["scen"] == s
        acts.append(z["act"][m][np.argsort(z["step"][m])].astype(np.int64))
    states, score = replay(bank, cfg, args.seed, acts)
    ref = np.array([float(r["score"]) for r in rows], np.float32)
    assert np.allclose(score, ref, atol=1e-4), "replay does not reproduce the saved scores"
    v0 = bank.v0.cpu().numpy()
    nl = bank.n_lanes.cpu().numpy()
    xe = bank.x_exit.cpu().numpy()
    xc = bank.x_cctv.cpu().numpy()

    wb = Workbook(write_only=True)

    # --- 1. README
    ws = wb.create_sheet("설명")
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 110
    info = [
        ("GoStop V3 정답 궤적 (BC용)", ""),
        ("시나리오", f"train split {S}개 (data/split.json 정렬 순서 = 시나리오 번호)"),
        ("시드", f"{args.seed} (fresh_draws=False, 다른 차 무작위 고정)"),
        ("데이터", f"data/expert_train_{args.data}.npz ({len(z['act']):,}행)"),
        ("찾은 방법", "시나리오마다 규칙 기반 운전자(숫자 7개)를 시뮬레이터로 수천 번 돌려 점수 최고를 선택 "
                    "(규칙 정책 3개 + 무작위 + CEM). 점수 같으면 행동 전환 적은 쪽."),
        ("검증", "이 파일의 행동을 시드 42에서 그대로 재생하면 아래 점수가 똑같이 나옴 (내보낼 때 다시 확인함). "
                "충돌·위험 차로 변경·단속 위반 0건, 안전 규칙이 막는 행동 0개."),
        ("", ""),
        ("행동 번호", "번호 = 차로×3 + 속도.  차로 0 유지 / 1 오른쪽(출구 방향) / 2 왼쪽,  속도 0 감속(−3) / 1 유지(0) / 2 가속(+1.5 m/s²)"),
    ] + [(f"  {a}  ({SHORT[a]})", ACT_NAME[a]) for a in range(9)] + [
        ("행동 요약 표기", "K/R/L = 유지/오른쪽/왼쪽,  - / 0 / + = 감속/유지/가속,  ×n = n스텝(0.1 s) 연속.  예: K+×30 R0×1 K0×12"),
        ("", ""),
        ("숫자 7개 (source=param)", ""),
        ("  t1", "첫 차로 변경(0→1)을 시작해도 되는 가장 이른 시각 [s]"),
        ("  d2", "첫 변경이 끝난 뒤 두 번째 변경(1→2, 출구 차로)까지 기다리는 시간 [s]"),
        ("  vA / vB / vC", "1차로 / 2차로 / 출구 차로에서의 목표 속도 [m/s]"),
        ("  tS / vA2", "1차로에 있을 때 tS초부터 목표 속도를 vA2로 변경 (30 = 사용 안 함)"),
        ("  공통 규칙", "앞차가 가까우면(s0 4 m + 1.0 s·v + 접근속도²/(2·2.5)) 감속. 원하는 행동이 안전 규칙에 막히면 가장 가까운 허용 행동."),
        ("  source가 규칙 이름", "gap_seeker / projected_gap / current_gap 정책(안전 규칙 적용)이 그대로 최고였던 시나리오. 이때 숫자 칸은 의미 없음."),
        ("", ""),
        ("시트", "상황별 요약: 상황별 성공 수·평균 점수 (수식). 시나리오별 점수: 1,500행, 노란 칸에 팀원 점수 입력하면 차이 계산. "
               "궤적: 스텝별 행동과 자차 상태 (시나리오 번호로 필터)."),
    ]
    for k, v in info:
        a = cell(ws, k)
        if k and not k.startswith("  "):
            a.font = Font(name=FONT, bold=True)
        ws.append([a, cell(ws, v)])

    # --- 2. per-situation summary (formulas over sheet 3)
    ws = wb.create_sheet("상황별 요약")
    header(ws, ["상황", "시나리오 수", "성공", "평균 점수", "최저 점수", "0.99 이상", "평균 시간효율",
                "비교: 규칙 최고 성공", "비교: 규칙 최고 평균 점수", "팀원 입력 수", "팀원 평균 점수", "평균 차이 (팀원−정답)"],
           [16, 11, 9, 11, 11, 10, 12, 14, 16, 11, 13, 16])
    rng = lambda col: f"'시나리오별 점수'!${col}$2:${col}${S + 1}"
    for i, t in enumerate(list(TYPES) + ["전체"]):
        r = i + 2
        key = KO.get(t, "전체")
        if t != "전체":
            cnt = f'=COUNTIF({rng("C")},A{r})'
            suc = f'=COUNTIFS({rng("C")},A{r},{rng("D")},1)'
            avg = f'=AVERAGEIF({rng("C")},A{r},{rng("E")})'
            mn = f'=_xlfn.MINIFS({rng("E")},{rng("C")},A{r})'
            hi = f'=COUNTIFS({rng("C")},A{r},{rng("E")},">=0.99")'
            te = f'=AVERAGEIF({rng("C")},A{r},{rng("F")})'
            rs = f'=COUNTIFS({rng("C")},A{r},{rng("X")},1)'
            ra = f'=AVERAGEIF({rng("C")},A{r},{rng("W")})'
            tn = f'=COUNTIFS({rng("C")},A{r},{rng("Y")},"<>")'
            ta = f'=IFERROR(AVERAGEIFS({rng("Y")},{rng("C")},A{r},{rng("Y")},"<>"),"")'
            td = f'=IFERROR(AVERAGEIFS({rng("Z")},{rng("C")},A{r},{rng("Z")},"<>"),"")'
        else:
            cnt = f'=COUNTA({rng("C")})'
            suc = f'=SUM({rng("D")})'
            avg = f'=AVERAGE({rng("E")})'
            mn = f'=MIN({rng("E")})'
            hi = f'=COUNTIF({rng("E")},">=0.99")'
            te = f'=AVERAGE({rng("F")})'
            rs = f'=SUM({rng("X")})'
            ra = f'=AVERAGE({rng("W")})'
            tn = f'=COUNT({rng("Y")})'
            ta = f'=IFERROR(AVERAGE({rng("Y")}),"")'
            td = f'=IFERROR(AVERAGE({rng("Z")}),"")'
        ws.append([cell(ws, key), cell(ws, cnt), cell(ws, suc), cell(ws, avg, "0.0000"), cell(ws, mn, "0.000"),
                   cell(ws, hi), cell(ws, te, "0.000"), cell(ws, rs), cell(ws, ra, "0.0000"), cell(ws, tn),
                   cell(ws, ta, "0.0000"), cell(ws, td, "+0.0000;-0.0000;0.0000")])

    # --- 3. per-scenario scores
    ws = wb.create_sheet("시나리오별 점수")
    ws.freeze_panes = "C2"
    cols = ["번호", "token", "상황", "성공", "점수", "시간효율", "출구 시각 [s]", "스텝 수", "차로 변경 수",
            "행동 전환 수", "충돌", "위험 차로 변경", "단속 위반", "출처", "t1", "d2", "vA", "vB", "vC", "tS", "vA2",
            "1차 탐색 점수", "비교: 규칙 최고 점수", "비교: 규칙 최고 성공", "팀원 점수 (입력)", "차이 (팀원−정답)",
            "차로 수", "출구 위치 [m]", "단속 시작 [m]", "출발 속도 [m/s]", "행동 요약"]
    header(ws, cols, [6, 22, 11, 6, 8, 8, 9, 7, 7, 7, 6, 8, 7, 12] + [6] * 7 + [10, 11, 11, 11, 12, 7, 9, 9, 9, 120])
    for i, r in enumerate(rows):
        f = first[r["token"]]
        n = i + 2
        lc = int(sum(1 for k in range(1, len(acts[i])) if states[i][k, 3] != states[i][k - 1, 3]))
        vals = [cell(ws, i), cell(ws, r["token"]), cell(ws, KO[r["situation"]]), cell(ws, int(float(r["success"]))),
                cell(ws, float(r["score"]), "0.0000"), cell(ws, float(r["time_eff"]), "0.000"),
                cell(ws, float(r["t_exit"]), "0.0"), cell(ws, len(acts[i])), cell(ws, lc),
                cell(ws, int(float(r["switches"]))), cell(ws, int(float(r["collision"]))),
                cell(ws, int(float(r["danger"]))), cell(ws, int(float(r["violation"]))), cell(ws, r["source"])]
        for p in ("t1", "d2", "vA", "vB", "vC", "tS", "vA2"):
            vals.append(cell(ws, float(r[p]) if r["source"] == "param" else None, "0.0"))
        vals += [cell(ws, float(r.get("first_pass_score") or f["score"]), "0.0000"),
                 cell(ws, float(f["rules_best_score"]), "0.0000"), cell(ws, int(float(f["rules_best_success"]))),
                 cell(ws, None, "0.0000", INPUT_FILL),
                 cell(ws, f'=IF(Y{n}="","",Y{n}-E{n})', "+0.0000;-0.0000;0.0000"),
                 cell(ws, int(nl[i])), cell(ws, float(xe[i]), "0.0"),
                 cell(ws, None if np.isnan(xc[i]) else float(xc[i]), "0.0"), cell(ws, float(v0[i]), "0.0"),
                 cell(ws, rle(list(acts[i])))]
        ws.append(vals)

    # --- 4. per-step trajectories
    ws = wb.create_sheet("궤적")
    ws.freeze_panes = "A2"
    header(ws, ["번호", "token", "스텝", "시각 [s]", "행동 번호", "행동", "가속도 [m/s²]", "자차 x [m]", "자차 y [m]",
                "자차 속도 [m/s]", "차로 (확정)", "차로 변경 중"], [6, 22, 6, 7, 8, 11, 10, 9, 8, 10, 8, 9])
    for i in range(S):
        tok = bank.tokens[i]
        for k, a in enumerate(acts[i]):
            x, y, v, ln, lca = states[i][k]
            ws.append([i, tok, k, round(k * cfg.dt, 1), int(a), ACT_NAME[a], ACC[a % 3], round(float(x), 2),
                       round(float(y), 2), round(float(v), 2), int(ln), int(lca)])
    wb.save(out)
    print("saved", out, "rows", sum(len(a) for a in acts))


if __name__ == "__main__":
    main()
