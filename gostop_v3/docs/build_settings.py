#!/usr/bin/env python3
"""The V3 settings sheet for teammates (docs/GoStop_V3_Settings.pdf).

Every number comes from gostop3/config.py, gostop3/synth.py or runs/eval_rules_test.json, so the
sheet cannot drift from the code. HTML is written next to the PDF; the PDF is printed with headless
Chrome.   python lab.py evaluate && python docs/build_settings.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gostop3 import SimConfig, ScenarioBank, read_split   # noqa: E402
from gostop3 import synth   # noqa: E402
from gostop3.synth import TYPES, TYPE_LABEL_KO   # noqa: E402

DOCS, RUNS, DATA = ROOT / "docs", ROOT / "runs", ROOT / "data"
OUT_HTML, OUT_PDF = DOCS / "GoStop_V3_Settings.html", DOCS / "GoStop_V3_Settings.pdf"
REASONS = (("collision", "충돌"), ("danger", "위험 차로 변경"), ("violation", "단속 구간 위반"),
           ("timeout", "시간 초과"), ("missed", "출구 놓침"))

CSS = """
 @page { size: A4; margin: 16mm 15mm 16mm 15mm; }
 body { font-family: "Noto Sans CJK KR", "Noto Sans KR", sans-serif; font-size: 10.2pt; line-height: 1.55; color: #1e2233; background: #ffffff; }
 h1 { font-size: 17pt; margin: 0 0 14px 0; padding-bottom: 6px; border-bottom: 1.5px solid #3755a6; }
 h2 { font-size: 13pt; margin: 16px 0 6px 0; border-left: 4px solid #3755a6; padding-left: 8px; break-after: avoid; }
 h3 { break-after: avoid; }
 h3 { font-size: 10.8pt; margin: 10px 0 2px 0; }
 p { margin: 4px 0 6px 0; }
 table { border-collapse: collapse; width: 100%; margin: 4px 0 8px 0; font-size: 9.4pt; }
 th, td { border: 1px solid #c9ccd6; padding: 4px 7px; vertical-align: top; text-align: left; }
 th { background: #eef2fb; }
 tr { break-inside: avoid; }
 table { break-inside: avoid; }
 ul { margin: 2px 0 6px 0; padding-left: 18px; } li { margin: 2px 0; }
 img { max-height: 225mm; max-width: 100%; width: auto; display: block; margin: 4px auto 2px auto; }
 .figblock { break-inside: avoid; }
 img.dist { width: 100%; max-height: none; }
 .cap { font-size: 8.8pt; color: #555; margin: 0 0 8px 0; }
 .num { text-align: right; }
 .note { background: #fff6e8; border-left: 3px solid #d98c2b; padding: 5px 9px; margin: 6px 0; font-size: 9.6pt; }
 table.keep { break-inside: avoid; }
 thead { display: table-header-group; }
"""


def fmt_range(r, unit="", nd=0):
    a, b = r
    return f"{a:.{nd}f}–{b:.{nd}f}{unit}"


def need_decel(gap, closing, margin=2.0, react=1.0):
    room = max(gap - margin - max(closing, 0.0) * react, 0.1)
    return closing ** 2 / (2 * room) if closing > 0 else 0.0


def control_results():
    """Per-situation success and exclusive failure reasons of the control group, plus references."""
    res = json.load(open(RUNS / "eval_rules_test.json"))
    st = np.array(res["stype"])
    out = {"n": len(st), "by": {}, "ref": {}}

    def arr(pol, k):
        return np.array([0 if v is None else v for v in res["policies"][pol]["per_scenario"][k]], float)

    keys = ("success", "collision", "danger", "violation", "timeout", "missed", "score", "at_fault", "reached", "time_eff")
    pc = {k: arr("current_gap", k) for k in keys}
    for t in TYPES:
        m = st == t
        reasons = {}
        taken = np.zeros(m.sum(), bool)
        for k, ko in REASONS:
            hit = (pc[k][m] > 0) & ~taken & (pc["success"][m] == 0)
            reasons[ko] = int(hit.sum()); taken |= hit
        out["by"][t] = {"n": int(m.sum()), "success": int(pc["success"][m].sum()), "reasons": reasons,
                        "score": float(pc["score"][m].mean()),
                        "danger_then_crash": int(((pc["danger"][m] > 0) & (pc["collision"][m] > 0)).sum())}
    out["success"] = int(pc["success"].sum()); out["score"] = float(pc["score"].mean())
    out["collision"] = int(pc["collision"].sum()); out["at_fault"] = int(pc["at_fault"].sum())
    out["danger"] = int(pc["danger"].sum()); out["violation"] = int(pc["violation"].sum())
    out["missed"] = int(pc["missed"].sum()); out["fail_n"] = int((pc["success"] == 0).sum())
    for pol in ("projected_gap", "gap_seeker", "never_change"):
        if pol in res["policies"]:
            out["ref"][pol] = {"success": int(arr(pol, "success").sum()), "collision": int(arr(pol, "collision").sum()),
                               "danger": int(arr(pol, "danger").sum()), "violation": int(arr(pol, "violation").sum()),
                               "score": float(arr(pol, "score").mean()),
                               "by": {t: int(arr(pol, "success")[st == t].sum()) for t in TYPES}}
    return out


def dataset_facts():
    split = read_split(DATA / "split.json")
    bank = ScenarioBank(DATA, sorted(split["test"]))
    st = bank.stype.numpy()
    test_by = {t: int((st == i).sum()) for i, t in enumerate(TYPES)}
    return {"test_by": test_by, "train": len(split["train"]), "test": len(split["test"]), "K": bank.K,
            "data_seed": bank.data_seed}


def build():
    cfg = SimConfig()
    road, act, car, jc, sp, rc = cfg.road, cfg.action, cfg.car, cfg.judge, cfg.speed, cfg.reward
    d = dataset_facts()
    c = control_results()
    dist = json.load(open(DOCS / "dist_stats.json"))
    counts = synth.DEFAULT_COUNTS
    total = sum(counts.values())
    vr = synth.V_LANE_FROM_RIGHT
    acc = ", ".join(f"{a:+.1f}".replace("+0.0", "0").replace("-", "−") for a in act.acc_levels)

    examples = [(25, 3), (20, 6), (15, 6), (12, 6), (15, 8)]
    ex_rows = ""
    for gap, cl in examples:
        nd = need_decel(gap, cl, jc.decel_margin, jc.react_time)
        verdict = "위험" if nd > jc.danger_decel else ("안전, 다만 경계에 가까움" if nd > 2.5 else "안전")
        ex_rows += f"<tr><td>{gap} m</td><td>{cl} m/s</td><td>{nd:.2f} m/s²</td><td>{verdict}</td></tr>"
    ex_rows += f"<tr><td>2.5 m</td><td>상관없음</td><td>상관없음</td><td>위험, 조건 1</td></tr>"

    def score_row(name, v0, v_ref, t_exit, contact=0, risky=0, reached=1):
        t_ref = road.x_exit / min(v0, v_ref)
        s_safe = 0 if contact else (jc.risk_factor if risky else 1)
        s_exit = 1 if reached else jc.missed_factor
        eff = max(0.0, min(1.0, 1 - (t_exit - t_ref) / jc.time_allow)) if reached else 1.0
        sc = s_safe * s_exit * eff
        return (f"<tr><td>{name}</td><td class=num>{s_safe:g}</td><td class=num>{s_exit:g}</td>"
                f"<td class=num>{t_ref:.1f} s</td><td class=num>{(f'{t_exit:.0f} s' if reached else '–')}</td>"
                f"<td class=num>{eff:.3f}</td><td class=num>{sc:.3f}</td></tr>")
    score_rows = "".join([
        score_row("A에서 바로 출구로", 20, 16, 11),
        score_row("B에서 정체 흐름에 맞춰 진입", 20, 7.5, 30),
        score_row("E에서 군집 뒤로 빠져 진입", 20, 15, 20),
        score_row("기다리다 늦게 진입", 20, 16, 26),
        score_row("위험 차로 변경 뒤 진입", 20, 16, 11, risky=1),
        score_row("단속 구간에서 변경해 진입", 20, 16, 11, risky=1),
        score_row("출구 놓침", 20, 16, 0, reached=0),
        score_row("충돌", 20, 16, 0, contact=1, reached=0),
    ])

    sit = {
        "free": (f"모든 차로 {fmt_range(synth.FREE_SPACING, ' m')} 간격, 차로 변경 확률 {synth.FREE_P_LC}/s. 출발할 때 1·2차로의 자차 주변 {synth.EGO_CLEAR:.0f} m는 비어 있음",
                 "간격을 보고 한 차로씩 오른쪽으로 옮겨 출구로"),
        "jam": (f"2·3차로가 x = {fmt_range(synth.JAM_X, ' m')}부터 {fmt_range(synth.JAM_V, ' m/s')}로 밀집(간격 {fmt_range(synth.JAM_SPACING, ' m')}). 1차로는 원활. "
                f"정체 차량은 각각 1/3 확률로 <b>이탈 · 양보 · 경쟁</b> 유형(아래 설명)",
                "속도를 줄여 정체 흐름에 맞추고, 양보하는 운전자 앞의 간격을 골라 끼어들기"),
        "accident": (f"2차로 또는 3차로(각 1/2)의 x = {fmt_range(synth.ACC_X, ' m')}부터 {fmt_range(synth.ACC_LEN, ' m')} 길이 구간이 정차 차량으로 막힘(끝은 최대 {synth.ACC_END_MAX:.0f} m, 출구 지점 전). "
                     f"구간 뒤부터 그 차로는 다시 쓸 수 있음. 막힌 구간 앞 {car.forced_dist:.0f} m 안의 그 차로 차량은 옆으로 빠져나옴",
                     "2차로가 막히면 구간 앞에서 건너거나 지나친 뒤 건너기. 3차로가 막히면 2차로에서 기다렸다가 구간이 끝난 뒤 출구 지점 전에 들어가기"),
        "cctv": (f"모든 차로 {fmt_range(synth.CCTV_SPACING, ' m')} 간격, 차로 변경 확률 {synth.CCTV_P_LC}/s. 출구 지점 {fmt_range(synth.CCTV_BEFORE_EXIT, ' m')} 전부터 출구 지점까지 "
                 f"<b>차로 변경 금지 구간</b>. 자차는 구간 시작 {fmt_range(synth.CCTV_NOTICE, ' m')} 전(인지 지점)에서야 알게 됨. 주변 차량은 구간 안에서 차로를 바꾸지 않음",
                 "인지한 뒤 남은 거리 안에 차로 변경을 모두 끝내기. 구간 안에서 시작한 변경은 위반"),
        "platoon": (f"2차로에 {synth.TRUCK_L:.0f} m 대형차 {synth.PLATOON_N[0]}–{synth.PLATOON_N[1]}대가 {fmt_range(synth.PLATOON_V, ' m/s')}로 {fmt_range(synth.PLATOON_GAP, ' m')} 간격으로 군집. "
                    f"선두는 출발 시 x = {fmt_range(synth.PLATOON_HEAD, ' m')}(출구 지점 전), 꼬리는 자차 옆이나 뒤까지 이어짐. 대형차는 차로를 바꾸지 않음",
                    "군집을 앞질러 선두 앞에서 건너거나, 속도를 줄여 군집을 보낸 뒤 건너기"),
    }
    sit_rows = "".join(f"<tr><td>{TYPE_LABEL_KO[t]}</td><td class=num>{counts[t]} / {d['test_by'][t]}</td><td>{sit[t][0]}</td><td>{sit[t][1]}</td></tr>"
                       for t in TYPES)
    ctrl_rows = ""
    for t in TYPES:
        b = c["by"][t]
        rs = " · ".join(f"{k} {v}" for k, v in b["reasons"].items() if v)
        extra = f" (위험 차로 변경 뒤 충돌 {b['danger_then_crash']})" if b["danger_then_crash"] else ""
        ctrl_rows += f"<tr><td>{TYPE_LABEL_KO[t]}</td><td class=num>{b['success']} / {b['n']}</td><td class=num>{b['score']:.3f}</td><td>{rs or '없음'}{extra}</td></tr>"
    ref = c["ref"]
    g, pj = ref["gap_seeker"], ref["projected_gap"]
    by = " / ".join(f"{TYPE_LABEL_KO[t][0]} {g['by'][t]}" for t in TYPES)
    ref_line = (f"<p>참고로, 간격이 닫히는 것을 예측만 하고 속도는 유지하는 예측 간격 규칙은 {pj['success']} / {c['n']}에 그치고(대부분 출구 놓침), "
                f"여기에 속도 조절(간격 맞추기, 뒤로 빠지기, 앞으로 나가기)을 더한 간격 맞춤 규칙은 {g['success']} / {c['n']}"
                f"(충돌 {g['collision']}, 위험 차로 변경 {g['danger']}, 단속 구간 위반 {g['violation']}, 평균 점수 {g['score']:.3f}; 상황별 {by})에 이릅니다. "
                f"두 규칙 모두 단속 구간을 모르고, 군집(E) 뒤로 빠지는 판단을 못 합니다. 손으로 짠 규칙으로도 이만큼 되므로 학습 플래너가 대조군을 크게 앞설 여지가 있습니다. "
                f"학습 플래너는 아직 측정 전입니다.</p>")

    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>GoStop 주행 상황 설정</title>
<style>{CSS}</style></head><body>
<h1>GoStop 주행 상황 설정 (최종 과제)</h1>
<p>과제: 3차로 도시고속도로의 1차로(가장 왼쪽)에서 출발해, 출구 차로인 3차로(가장 오른쪽)로 안전하게 옮겨 가는 것입니다. x = {road.x_exit:.0f} m부터 도로가 본선 2차로 + 분리된 우측 1차로로 바뀌어 더는 3차로로 옮길 수 없으므로, 그 지점을 지날 때 3차로에 자리 잡고 있어야 합니다. 상황 다섯 개는 팀에서 확정했습니다(2026-11-10). 원활한 교통, 운전자 유형이 섞인 정체, 2차로 또는 3차로 일부 구간이 사고로 막힘, 차로 변경 금지 단속 구간을 뒤늦게 알게 됨, 2차로를 길게 점유한 저속 군집입니다.</p>
<div class="note">핵심 설정: 3차로 고정, 별도의 출구 구간 없이 3차로 자체가 출구 차로(x = {road.x_exit:.0f} m부터 본선과 분리), 정체 운전자 유형(이탈·양보·경쟁), 유한한 사고 구간(뒤에서 다시 열림), 단속 구간과 인지 지점, 움직이는 막힌 구간인 군집, 곱셈식 점수(충돌 0, 위험·위반 ×{jc.risk_factor}, 출구 놓침 ×{jc.missed_factor}).</div>

<h2>공통 조건</h2>
<table><tr><th style="width:18%">항목</th><th>값</th></tr>
<tr><td>도로</td><td>직선 도시고속도로, 같은 방향 3차로, 차로 폭 {road.lane_w} m, 길이 {road.length:.0f} m, 제한속도 {road.v_limit:.0f} m/s(약 {road.v_limit * 3.6:.0f} km/h). 차로 번호는 왼쪽부터 1차로.</td></tr>
<tr><td>출구</td><td>3차로가 곧 출구 차로입니다. x = {road.x_exit:.0f} m(<b>출구 지점</b>)부터 도로가 본선 2차로 + 분리된 우측 1차로로 바뀌어 2차로와 3차로 사이를 넘을 수 없습니다. 자차의 뒤 범퍼가 이 지점을 지날 때 3차로에 완전히 자리 잡고 있으면 출구에 진입한 것입니다. 모든 시나리오에서 같습니다.</td></tr>
<tr><td>시간</td><td>한 에피소드 최대 {cfg.t_max:.0f}초, {cfg.dt}초마다 판단. 첫 접촉, 출구 진입, 출구 놓침(3차로에 자리 잡지 못한 채 출구 지점을 지남)에서 종료</td></tr>
<tr><td>차량 크기</td><td>승용차 {cfg.veh.car_l} × {cfg.veh.car_w} m, 대형차 {cfg.veh.truck_l:.0f} × {cfg.veh.truck_w} m. 위치는 차량 중심 기준, 자차 출발점이 x = 0</td></tr></table>

<h3>자차</h3>
<ul>
<li>1차로 x = 0에서 {fmt_range(synth.V0, ' m/s')}로 출발합니다. 출구까지 차로 변경이 2번 필요합니다.</li>
<li>판단은 9가지입니다. 차로 명령 3개는 유지, 오른쪽, 왼쪽이고 가감속 3단계는 {acc} m/s²입니다.</li>
<li>속도는 {act.v_min:.0f}–{road.v_limit:.0f} m/s 안에서 움직입니다. 정체에서는 멈출 수 있습니다.</li>
<li>차로 변경은 {act.lc_duration:.0f}초가 걸리고, 시작하면 중간에 멈출 수 없습니다.</li>
<li>정책이 볼 수 있는 것은 자기 상태, 출구 지점까지의 거리, 단속 구간을 알게 됐는지와 알고 있는 차로 변경 마감까지의 거리, 그리고 왼쪽·현재·오른쪽 차로에서 가장 가까운 앞차와 뒤차의 간격과 상대 속도뿐입니다(32개 수치). 미래 위치, 다른 운전자의 유형이나 의도, 인지 지점 전의 단속 구간은 볼 수 없습니다.</li>
</ul>

<h3>주변 차량</h3>
<ul>
<li>모든 차량은 IDM(a={car.a_max}, b={car.b_comf}, s₀={car.s0} m, T={car.T} s)으로 자기 차로(변경 중이면 목표 차로 포함)의 앞차를 따릅니다. 옆 차로에서 자기 차로로 들어오기 시작한 차도 그 순간부터 앞차로 봅니다(방향지시등과 기울어짐이 보이는 것과 같음). 차로별 희망 속도는 3차로 {fmt_range(vr[0], ' m/s')}, 2차로 {fmt_range(vr[1])}, 1차로 {fmt_range(vr[2], ' m/s')}이고 차량마다 ±{synth.V_JITTER:.0f} m/s 다릅니다.</li>
<li>자차가 앞으로 끼어들면 감속하지만, 사람 운전자처럼 {car.react_time:.0f}초가 지나서야 반응합니다.</li>
<li>차로 변경: 상황별 확률(초당 {synth.JAM_P_LC}–{synth.CCTV_P_LC})로 왼쪽 또는 오른쪽을 시도하되, 자기 안전 조건이 맞을 때만 {car.lc_duration:.0f}초 동안 바꿉니다. 조건은 목표 차로 앞 간격 > {car.safe_front_s0:.0f} m + {car.safe_front_T} s × 속도, 뒤 간격 > {car.safe_rear_gap:.0f} m, 그리고 앞뒤 누구도 {car.safe_decel:.0f} m/s²보다 세게 감속할 필요가 없어야 한다는 것입니다. 이 확인에서 자차도 다른 차량과 똑같이 취급됩니다.</li>
<li>사고로 막힌 구간 앞 {car.forced_dist:.0f} m 안의 그 차로 차량은 옆 차로로 빠져나가려 하고, 못 빠지면 정차 차량 뒤에 멈춥니다. 대형차와 사고 정차 차량은 차로를 바꾸지 않습니다. 단속 구간 안에서는 아무도 차로를 바꾸지 않습니다.</li>
<li><b>분리대</b>: 2차로와 3차로 사이의 차로 변경은 변경이 끝날 때 앞 범퍼가 출구 지점({road.x_exit:.0f} m) 전에 있을 때만 시작합니다. 출구 지점 뒤에서는 주변 차량도 2·3차로를 넘지 않습니다.</li>
<li><b>동시 변경</b>: 두 차가 같은 순간 같은 차로로 들어가려 하면, 앞차를 먼저 들여보낸다고 보고 뒤차가 안전 조건을 다시 확인합니다. 맞지 않으면 뒤차는 다음 순간 다시 시도합니다.</li>
<li><b>출발 속도</b>: 시작 배치에서 각 차는 같은 차로의 앞차 뒤에 {synth.START_DECEL:.0f} m/s² 감속으로 멈출 수 있는 속도 이하로 출발합니다. 예를 들어 정체 꼬리 바로 뒤에 놓인 차는 처음부터 조금 느립니다.</li>
<li><b>주변 차량끼리는 겹치지 않습니다.</b> 시나리오 2,000개 전부를, 주변 차량만 {cfg.t_max:.0f}초 동안 돌리고 또 대조군과 참고 규칙들이 주행하는 동안 돌려서, 주변 차량끼리 겹친 경우가 0건임을 확인했습니다. 테스트로도 고정했습니다.</li>
</ul>

<h3>정체 운전자 유형 (B에서만)</h3>
<p>정체 차량 하나하나가 출발 때 세 유형 중 하나를 1/3씩 받습니다. 유형은 정책에 보이지 않고, 행동으로만 드러납니다. 자차가 어떤 운전자의 <b>바로 왼쪽 차로</b>에서 차로를 바꾸지 않은 채 그 운전자 중심의 {car.req_behind:.0f} m 뒤에서 {car.req_ahead:.0f} m 앞 사이에 있으면, 그 운전자는 자차가 자기 차로에 들어오고 싶어 한다고 봅니다(방향지시등 대신 '옆에 붙어 있음'이 신호입니다).</p>
<table><tr><th style="width:12%">유형</th><th>행동</th><th style="width:34%">자차에게 뜻하는 것</th></tr>
<tr><td>이탈</td><td>정체에서 빠져나가려고 초당 {car.leave_p_lc} 확률로 <b>왼쪽</b> 차로 변경을 시도합니다(안전 조건이 맞을 때만).</td><td>앞에 간격이 새로 생기지만, 1차로에 있는 자차 앞으로 끼어들 수도 있습니다.</td></tr>
<tr><td>양보</td><td>옆에 붙은 자차를 자기 앞차로 삼아 IDM으로 따라가며 간격을 엽니다(감속은 최대 {abs(car.yield_decel):.0f} m/s²). 자차가 들어온 뒤에는 바로 반응합니다.</td><td>이 운전자 앞의 간격이 열립니다. 속도를 맞춰 기다리면 들어갈 수 있습니다.</td></tr>
<tr><td>경쟁</td><td>자차가 옆에 있는 동안 자기 앞차에 바짝 붙습니다(T={car.compete_T} s, s₀={car.compete_s0:.0f} m, 가속 최대 {car.compete_a_max} m/s²). 자차가 들어오기 전까지는 자차를 무시합니다.</td><td>이 운전자 앞의 간격은 닫힙니다. 다른 간격을 찾아야 합니다.</td></tr></table>

<h2>다섯 상황</h2>
<p>모두 시작할 때의 배치이고, 그 뒤의 움직임은 시뮬레이션이 정합니다. 상황마다 자차 속도와 교통 배치가 무작위입니다. 시작 배치 예는 표 다음 그림에 있습니다.</p>

<div style="break-inside: avoid"><table><tr><th style="width:14%">상황</th><th style="width:9%">개수 (전체 / 평가)</th><th style="width:46%">교통</th><th>해야 할 행동</th></tr>
{sit_rows}</table></div>
<div class="figblock"><img src="fig_situations.png">
<p class="cap">그림. 다섯 상황의 시작 배치 예(평가 세트). 파란색 자차, 회색 승용차, 진회색 대형차, 빨간색 사고 정차 차량. B의 주황·초록·보라는 이탈·양보·경쟁 운전자. 연한 노란색이 출구 차로(3차로), 갈색 점선이 출구 지점(그 뒤로 2·3차로 사이가 분리대로 막힘), D의 빗금이 단속 구간, 빨간 점선이 인지 지점입니다.</p></div>
<ul>
<li>B는 1차로를 달리던 속도로는 들어갈 수 없습니다. 정체 흐름({fmt_range(synth.JAM_V)} m/s)까지 속도를 줄이고, 양보하는 운전자 앞처럼 열리는 간격에 맞춰야 합니다.</li>
<li>C에서 막힌 구간은 유한하고 늦어도 {synth.ACC_END_MAX:.0f} m에서 다시 열립니다. 2차로가 막히면 구간 앞에서 건너려 서두르거나(두 번의 변경에 약 6초), 1차로로 지나친 뒤 속도를 크게 줄여 건너야 합니다. 3차로(출구 차로)가 막히면 구간이 끝나는 곳과 출구 지점 사이(최소 30 m)에서 들어가야 하므로, 2차로에서 속도를 줄여 기다리는 판단이 필요합니다.</li>
<li>D에서 인지 지점 전에는 단속 구간을 모르므로 평소대로 여유를 부리면, 알게 된 순간 남은 거리가 부족할 수 있습니다. 구간 안에서 시작한 차로 변경은 위반으로 기록하고, 주행은 계속됩니다.</li>
<li>E의 군집은 사고 구간이 움직이는 것과 같습니다. 선두는 출구 구간 전에서 출발하지만 {fmt_range(synth.PLATOON_V)} m/s로 전진하므로, 앞지르려면 자차가 더 빨라야 하고, 뒤로 빠지려면 군집 전체가 지나갈 때까지 속도를 줄여야 합니다.</li>
</ul>
<p>데이터는 시나리오 {total:,}개(seed {d['data_seed']})를 학습 {d['train']:,}개와 평가 {d['test']}개로 나눴습니다. 상황당 학습 {synth.PER_TYPE_TRAIN}개 / 평가 {synth.PER_TYPE_TEST}개입니다. 학습 중에는 같은 시나리오를 다시 만나도 주변 차량의 무작위 추첨이 새로 뽑히고, 평가에서는 고정됩니다.</p>



<h2>주변 차량의 속도와 행동 분포</h2>
<p>아래 두 그림은 생성된 시나리오 {total:,}개 전체에서 뽑은 분포입니다. 속도는 시나리오 파일에 들어 있는 값을 그대로 세었고, 차로 변경 횟수는 자차 없이 주변 차량만 20초 동안 돌려 셌습니다. 그래서 그림이 코드와 데이터를 그대로 보여 줍니다.</p>
<div class="figblock"><img class="dist" src="fig_speed_dist.png">
<p class="cap">그림. 속도 분포. 각 범위에서 균등하게 뽑고, 차량마다 ±1 m/s(대형차 ±0.5 m/s)를 더 흔듭니다. 그래서 차로별 희망 속도가 사다리꼴 모양입니다. 출발 속도는 희망 속도와 같고, 앞차 뒤에 {synth.START_DECEL:.0f} m/s²로 멈출 수 없는 {100 * dist['capped_share']:.1f}%의 차만 출발 속도를 낮췄습니다.</p></div>
<div class="figblock"><img class="dist" src="fig_behaviour_dist.png">
<p class="cap">그림. 행동 분포. 왼쪽 위: 매 순간(0.1초) 이 확률 × 0.1로 차로 변경을 시도합니다. 방향은 왼쪽·오른쪽 1/2씩이고, 이탈 운전자는 항상 왼쪽입니다. 오른쪽 위: 시도 확률별로 한 대가 t초 안에 한 번이라도 시도할 확률입니다. 오른쪽 아래: 20초 동안 장면 전체의 무작위 시도 횟수, 그중 안전 조건을 통과해 실행된 횟수, 사고 구간 {car.forced_dist:.0f} m 앞에서 강제로 빠져나간 횟수입니다. 무작위 시도 중 실행되는 비율은 {' · '.join(f"{TYPE_LABEL_KO[t][0]} {100 * dist['lane_changes_20s'][t]['executed'] / max(dist['lane_changes_20s'][t]['attempts'], 1e-9):.0f}%" for t in TYPES)}입니다.</p></div>

<h2>판정</h2>
<p>시나리오마다 성공 또는 실패로 기록합니다.</p>
<ul>
<li><b>주행 성공</b>: 충돌이 없고, 위험 차로 변경이 없고, 단속 구간 위반이 없고, 출구에 진입해야 합니다. 다섯 상황 모두 같은 기준입니다.</li>
<li><b>위험 차로 변경</b>: 차로를 바꾸는 동안과 끝난 뒤 {jc.lc_window:.0f}초까지 봅니다. 목표 차로 차와의 간격이 {jc.danger_gap:.0f} m 미만이 되면 위험입니다. 뒤차가 {jc.react_time:.0f}초 동안 그대로 달린 뒤 {jc.danger_decel:.0f} m/s²보다 세게 감속해야 하는 경우도 위험입니다.</li>
<li><b>단속 구간 위반</b>: 자차 중심이 단속 구간 시작을 지난 뒤 차로 변경을 시작한 경우입니다. 구간 시작 전에 시작해 구간 안에서 끝나는 변경은 위반이 아닙니다.</li>
<li><b>출구 진입</b>: 뒤 범퍼가 출구 지점({road.x_exit:.0f} m)을 지날 때 3차로에 완전히 들어가 {jc.lc_window:.0f}초가 지난 상태입니다. <b>출구 놓침</b>: 앞 범퍼가 출구 지점을 지날 때 3차로가 아니거나 차로 변경 중인 경우. <b>시간 초과</b>: {cfg.t_max:.0f}초 안에 어느 쪽도 아닌 경우.</li>
<li><b>책임 충돌</b>: 자차가 차로 변경 중이거나 변경 종료 후 {jc.fault_window:.0f}초 이내의 접촉, 또는 상대 차량의 중심이 자차 뒤에 있지 않은 접촉입니다. 정상 주행 중 뒤에서 받힌 접촉만 책임이 없습니다.</li>
</ul>

<h2>위험 차로 변경 판정 기준</h2>
<p>차로를 바꿀 때 목표 차로의 다른 차를 위험하게 만들었는지 보는 판정입니다. 시뮬레이터가 위치와 속도로 계산하고 정책은 이 계산을 볼 수 없습니다.</p>
<h3>언제 보는가</h3>
<ul>
<li>차로 변경을 시작한 순간부터 변경이 끝나고 {jc.lc_window:.0f}초가 지날 때까지, 총 {act.lc_duration + jc.lc_window:.0f}초 동안 봅니다. 이 동안 {cfg.dt}초마다 다시 계산하고, 한 번이라도 아래 조건에 걸리면 그 시나리오는 위험 차로 변경으로 기록됩니다.</li>
<li>목표 차로는 자차가 들어가려는 차로입니다. 그 차로를 달리는 차량과 그 차로로 들어오는 중인 차량을 모두 봅니다.</li>
</ul>
<h3>조건 1. 간격이 너무 가까움</h3>
<p>목표 차로의 앞차나 뒤차와의 범퍼 사이 간격이 {jc.danger_gap:.0f} m 미만이 되면 위험입니다.</p>
<h3>조건 2. 뒤차가 급제동해야 함</h3>
<p>목표 차로 뒤차가 자차보다 빠르게 다가오고 있을 때, 그 뒤차가 부딪히지 않으려면 얼마나 세게 감속해야 하는지를 계산합니다. 이 값이 {jc.danger_decel:.0f} m/s²를 넘으면 위험입니다.</p>
<table><tr><td style="width:22%">필요 감속도</td><td>접근 속도² ÷ ( 2 × ( 범퍼 간격 − {jc.decel_margin:.0f} m − 접근 속도 × {jc.react_time:.0f} s ) )</td></tr>
<tr><td>접근 속도</td><td>뒤차 속도 − 자차 속도. 뒤차가 더 느리면 0으로 보아 위험하지 않습니다.</td></tr>
<tr><td>− 접근 속도 × {jc.react_time:.0f} s</td><td>뒤차 운전자가 {jc.react_time:.0f}초 동안 알아채지 못하고 그대로 달리며 좁히는 거리입니다.</td></tr>
<tr><td>− {jc.decel_margin:.0f} m</td><td>멈춘 뒤에도 남겨야 하는 최소 간격입니다.</td></tr></table>
<h3>계산 예시</h3>
<table><tr><th>범퍼 간격</th><th>접근 속도</th><th>필요 감속도</th><th>판정</th></tr>{ex_rows}</table>

<h2>점수 계산 방식</h2>
<p>점수는 시나리오 하나를 0에서 1 사이의 숫자 하나로 평가한 값입니다. 팀 결정(2026-11-10)에 따라 <b>충돌에 가장 큰 벌</b>을 주고, 출구를 못 나간 것은 전보다 약하게 벌하며, 위험도와 시간 효율을 <b>곱해서</b> 반영합니다. 문서에는 평가 {d['test']}개 점수의 평균을 씁니다.</p>
<table><tr><td style="width:22%">점수</td><td>[안전] × [출구 진입] × [시간 효율]</td></tr>
<tr><td>[안전]</td><td>접촉(책임 여부 무관)이 있으면 <b>0</b>. 접촉은 없지만 위험 차로 변경이나 단속 구간 위반이 있으면 <b>{jc.risk_factor}</b>. 둘 다 없으면 1.</td></tr>
<tr><td>[출구 진입]</td><td>{cfg.t_max:.0f}초 안에 3차로에 자리 잡은 채 출구 지점을 지났으면 1, 출구를 놓치거나 시간이 다 됐으면 <b>{jc.missed_factor}</b>.</td></tr>
<tr><td>[시간 효율]</td><td>출구에 진입했으면 1 − (진입 시각 − 기준 시각) ÷ {jc.time_allow:.0f}초를 0과 1 사이로 자른 값. 진입하지 못했으면 1(출구 진입 항목이 이미 벌함).</td></tr>
<tr><td>기준 시각</td><td>출구 지점까지의 거리 {road.x_exit:.0f} m ÷ min(자차 처음 속도, 3차로 차량들의 처음 평균 속도). 정체처럼 어차피 느린 상황에서는 기준도 늦어지므로, 흐름에 맞춰 들어간 주행이 손해를 보지 않습니다.</td></tr></table>
<h3>계산 예시</h3>
<table><tr><th>경우</th><th>[안전]</th><th>[출구 진입]</th><th>기준 시각</th><th>진입 시각</th><th>[시간 효율]</th><th>점수</th></tr>{score_rows}</table>
<p class="cap">기준 시각 예: 자차 20 m/s, 3차로 16 m/s → {road.x_exit:.0f} ÷ 16 = {road.x_exit / 16:.1f}초. 정체(7.5 m/s)면 {road.x_exit:.0f} ÷ 7.5 = {road.x_exit / 7.5:.1f}초.</p>
<p>주행 성공은 성공과 실패만 가르고, 점수는 실패 안에서도 충돌(0)과 출구 놓침({jc.missed_factor})을, 성공 안에서도 얼마나 머뭇거리지 않고 들어갔는지를 구분합니다. 합격 기준은 주행 성공 수와 평균 점수가 모두 대조군보다 좋아지기를 요구합니다.</p>
<p>학습용 보상(판정과 별개): 진행 {rc.progress:+.0f}, 출구 진입 {rc.exit_bonus:+.0f}, 책임 충돌 {rc.at_fault:+.0f}, 무책임 접촉 {rc.collision:+.0f}, 위험 차로 변경 {rc.danger:+.0f}, 단속 구간 위반 {rc.violation:+.0f}, 출구 놓침 {rc.missed:+.0f}, 차로 변경 시작마다 {rc.lane_change:+.1f}. 가중치는 학습 단계에서 조정할 수 있는 가설입니다.</p>

<h2>대조군과 그 결과</h2>
<p>대조군은 <b>현재 간격 규칙</b>입니다(팀 결정: 너무 잘 성공하면 바꾸기로 했으나 아래 결과로 유지). 오른쪽 차로의 앞뒤 범퍼 간격이 지금 둘 다 {synth.BASELINE_GAP:.0f} m를 넘으면 바로 한 차로 오른쪽으로 옮기고, 3차로에 닿을 때까지 이를 반복합니다. 속도는 처음 속도를 유지하되, 앞차가 가까우면 감속합니다(공통 순항 제어기: 앞차와의 거리가 {sp.lead_s0:.0f} m + {sp.lead_T} s × 속도 + 접근 속도² ÷ (2 × {sp.lead_decel:.0f} m/s²)보다 짧으면 감속). 간격이 닫히는 속도, 출구까지 남은 거리, 단속 구간, 다른 차량의 차로 변경은 보지 않습니다. 평가 {c['n']}개에서 {c['success']}개 성공입니다.</p>
<table><tr><th style="width:16%">상황</th><th style="width:12%">대조군 성공</th><th style="width:10%">평균 점수</th><th>실패 이유</th></tr>
{ctrl_rows}
<tr><td><b>전체</b></td><td class=num><b>{c['success']} / {c['n']}</b></td><td class=num><b>{c['score']:.3f}</b></td><td>충돌 {c['collision']}(모두 책임 충돌 {c['at_fault']}), 위험 차로 변경 {c['danger']}, 단속 구간 위반 {c['violation']}, 출구 놓침 {c['missed']}, 실패 {c['fail_n']}건</td></tr></table>
<p>실패 이유는 시나리오마다 하나만 셉니다(충돌 → 위험 차로 변경 → 단속 구간 위반 → 시간 초과 → 출구 놓침 순). 위험 차로 변경 뒤 충돌한 경우는 충돌로 세고 괄호에 적었습니다.</p>
{ref_line}
</body></html>"""
    OUT_HTML.write_text(html, encoding="utf-8")
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome:
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                        f"--print-to-pdf={OUT_PDF}", str(OUT_HTML)], check=True, capture_output=True, timeout=120)
        print("PDF:", OUT_PDF)
    else:
        print("Chrome이 없어 HTML만 생성했습니다:", OUT_HTML)
    return OUT_PDF


if __name__ == "__main__":
    build()
