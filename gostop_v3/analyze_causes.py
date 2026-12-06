"""Why does the policy fail? Tests of the two main failure groups found by analyze_failures.py.

    python analyze_causes.py --model runs/ppo_bc_dagger_r2.pt

(1) Missed exit / timeout after the needed right change kept being blocked. For each case:
    * solvable?          the privileged planner (knows the future) searches from the start, and from the
                         policy's own state (replaying its actions) at the first block and every 1 s after;
                         the last take-over time from which a safe success still exists = point of no return
    * what was needed    the planner's continuation from the first block vs the policy's own actions over
                         the next 5 s (share of braking) -> does the solution need slowing down / waiting?
    * observable?        the planner's change goes in front of / behind which target-lane car; the policy
                         observes only the NEAREST car behind it in the target lane, so a gap behind that car
                         is not in its observation at the time of the block
(2) Dangerous lane change the rule allowed. The rule assumes every vehicle (ego included) keeps its current
    speed for 4 s. For each case the vehicle that came closest in the target lane is found and its speed
    change, lane at the start and driver type are reported, with the ego's own speed change.
Writes runs/causes_<model>.md and .json.
"""
import argparse
import json
import os

import numpy as np
import torch

from analyze_failures import cause, record
from gostop3.config import SimConfig
from gostop3.data import load_subset, read_split
from gostop3.env import VecEnv
from gostop3.planner import (NEVER, PARAMS, RULE_NAMES, Best, cem_population, initial_population, quantize,
                             sample_uniform, simulate)
from gostop3.ppo import ActorCritic
from gostop3.synth import TYPES

DTYPE = {0: "보통", 1: "이탈형", 2: "양보형", 3: "경쟁형"}
KO = {"free": "A 원활", "jam": "B 정체", "accident": "C 사고", "cctv": "D 단속", "platoon": "E 군집"}


def replay_record(bank, cfg, ids, A, seed):
    """Open-loop replay of action rows A (n, T); records ego and all cars every step."""
    n, T = A.shape
    env = VecEnv(bank, cfg, num_envs=n, scenario_ids=ids, auto_reset=False, seed=seed)
    env.reset(ids)
    At = torch.as_tensor(A, device=bank.v0.device)
    K = bank.K
    R = {k: np.full((n, T), np.nan, np.float32) for k in ("ex", "ey", "ev", "lane", "lc")}
    for k in ("cx", "cy", "cv", "cp"):
        R[k] = np.full((n, T, K), np.nan, np.float32)
    ep = {}
    for t in range(T):
        if not bool(env.alive.any()):
            break
        live = env.alive.cpu().numpy()
        for k, v in (("ex", env.x), ("ey", env.y), ("ev", env.v), ("lane", env.lane), ("lc", env.lc_active)):
            R[k][live, t] = v.float().cpu().numpy()[live]
        for k, v in (("cx", env.c_x), ("cy", env.c_y), ("cv", env.c_v), ("cp", env.c_pres)):
            R[k][live, t] = v.float().cpu().numpy()[live]
        _, _, _, info = env.step(At[:, t])
        if "episode" in info:
            e = info["episode"]
            j = e["env_index"].cpu().numpy()
            for k, v in e.items():
                if k != "env_index":
                    ep.setdefault(k, np.full(n, np.nan))[j] = v.cpu().numpy()
    return R, ep


def search(bank, cfg, scen, PA, t0, v_now, seed, n_random=96, cem_rounds=2, cem_new=64):
    """Best safe continuation per (scenario, take-over step). Returns Best and the group arrays."""
    G = len(scen)
    rng = np.random.default_rng(0)
    best = Best(G)
    pool = {"scen": [], "params": [], "rule": [], "score": [], "sw": []}
    pre = (torch.as_tensor(PA), None, t0)

    def run(grp, P, rule):
        r = simulate(bank, cfg, scen[grp], P, rule_id=rule, seed=seed, prefix=(pre[0], grp, t0))
        best.update(grp, P, rule, r)
        for k, v in (("scen", grp), ("params", P), ("rule", rule), ("score", r["score"]), ("sw", r["switches"])):
            pool[k].append(v)

    grp = np.repeat(np.arange(G), len(RULE_NAMES))
    run(grp, np.zeros((len(grp), len(PARAMS)), np.float32), np.tile(np.arange(len(RULE_NAMES)), G))
    D, Dg = [], []
    for g in range(G):
        for t1 in (0.0, 1.0, 2.0, 4.0):
            for d2 in (0.0, 1.0):
                for v in (v_now[g], 4.0, 8.0, 12.0, 16.0, 22.0):
                    D.append([t1, d2, v, v, 22.0, NEVER, v]); Dg.append(g)
    P = np.concatenate([quantize(np.array(D, np.float32)), sample_uniform(rng, G * n_random)])
    grp = np.concatenate([np.array(Dg), np.repeat(np.arange(G), n_random)])
    run(grp, P, np.full(len(grp), -1, np.int64))
    for c in range(cem_rounds):
        cat = {k: np.concatenate(v) for k, v in pool.items()}
        floor = np.ones(len(PARAMS), np.float32) * (0.5 ** c) + 0.25
        grp, P = cem_population(cat["scen"], cat["params"], cat["score"], cat["sw"], cat["rule"], G, 8, cem_new, rng, floor)
        run(grp, P, np.full(len(grp), -1, np.int64))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo_bc_dagger_r2.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = ActorCritic.load(args.model, device=dev)
    model.eval()
    cfg = SimConfig.from_dict(ck["sim_cfg"])
    bank = load_subset("data", read_split("data/split.json"), "test", device=dev)
    stype = bank.stype.cpu().numpy()
    S, T = bank.S, cfg.steps + 1
    Rp, ep = record(model, bank, cfg, args.seed, rule=True)
    act = np.nan_to_num(Rp["act"], nan=0).astype(np.int64)
    fail = np.flatnonzero(ep["success"] < 0.5)
    causes = {i: cause(i, Rp, ep, bank, cfg) for i in fail}
    lw = cfg.road.lane_w
    out = {"model": args.model, "missed": [], "danger": []}

    # ---------------- (1) missed / timeout after being blocked
    miss = [i for i in fail if ep["missed"][i] > 0 or ep["timeout"][i] > 0]
    groups = []          # (scenario, t0)
    first_block = {}
    for i in miss:
        L = int(ep["length"][i])
        lane, lc, want = Rp["lane"][i, :L], Rp["lc"][i, :L], Rp["want"][i, :L]
        right = int(bank.n_lanes[i]) - 1
        blk = np.flatnonzero((want // 3 == 1) & (act[i, :L] // 3 != 1) & (lc < 0.5) & (lane < right))
        tb = int(blk[0]) if len(blk) else 0
        first_block[i] = tb
        groups.append((i, 0))
        for t0 in range(max(tb, 1), L, 10):
            groups.append((i, t0))
    gs = np.array([g[0] for g in groups]); gt = np.array([g[1] for g in groups])
    v_now = Rp["v"][gs, gt]
    best = search(bank, cfg, gs, act[gs], gt, v_now, args.seed)
    succ = best.res["success"] > 0.5
    # planner continuation from the first block, recorded with all cars
    sel = [k for k, (i, t0) in enumerate(groups) if t0 == max(first_block[i], 1)]
    res_c, O, Ac = simulate(bank, cfg, gs[sel], best.params[sel], rule_id=best.rule[sel], seed=args.seed, record=True,
                            prefix=(torch.as_tensor(act[gs[sel]]), np.arange(len(sel)), gt[sel]))
    A_plan = np.zeros((len(sel), T), np.int64)
    for k, a in enumerate(Ac):
        A_plan[k, :len(a)] = a
    Rpl, _ = replay_record(bank, cfg, gs[sel], A_plan, args.seed)
    Rpo, _ = replay_record(bank, cfg, gs[sel], act[gs[sel]], args.seed)
    for k, i in enumerate(gs[sel]):
        tb = int(gt[sel][k])
        mine = [(t0, bool(succ[j])) for j, (ii, t0) in enumerate(groups) if ii == i and t0 > 0]
        ok_times = [t0 for t0, s in mine if s]
        from_start = bool(succ[[j for j, (ii, t0) in enumerate(groups) if ii == i and t0 == 0][0]])
        H = 50
        pol_brake = float(np.mean(act[i, tb:tb + H] % 3 == 0))
        pla_brake = float(np.mean(A_plan[k, tb:tb + H] % 3 == 0)) if succ[sel[k]] else None
        dv_pol = float(Rpo["ev"][k, min(tb + H, T - 1)] - Rpo["ev"][k, tb]) if not np.isnan(Rpo["ev"][k, min(tb + H, T - 1)]) else None
        dv_pla = float(Rpl["ev"][k, tb + H] - Rpl["ev"][k, tb]) if succ[sel[k]] and not np.isnan(Rpl["ev"][k, tb + H]) else None
        # observability: which target-lane car did the planner's change go behind?
        obs_note = None
        if succ[sel[k]]:
            lane_p = Rpl["lane"][k]
            st = np.flatnonzero(np.diff(lane_p[tb:]) > 0)
            if len(st):
                ts = tb + int(st[0]) + 1                     # committed-lane switch = change start
                tgt = lane_p[ts]
                yt = ((int(bank.n_lanes[i]) - 1) / 2 * lw) - tgt * lw
                inl = lambda t: (np.abs(Rpl["cy"][k, t] - yt) < lw / 2) & (Rpl["cp"][k, t] > 0.5)
                ex = Rpl["ex"][k, ts]
                behind = np.flatnonzero(inl(ts) & (Rpl["cx"][k, ts] < ex))
                rear_at_ts = behind[np.argmax(Rpl["cx"][k, ts][behind])] if len(behind) else None
                ex0 = Rpo["ex"][k, tb]
                behind0 = np.flatnonzero(inl(tb) & (Rpo["cx"][k, tb] < ex0))
                order0 = behind0[np.argsort(-Rpo["cx"][k, tb][behind0])] if len(behind0) else np.array([], int)
                ahead0 = np.flatnonzero(inl(tb) & (Rpo["cx"][k, tb] >= ex0))
                order_a = ahead0[np.argsort(Rpo["cx"][k, tb][ahead0])] if len(ahead0) else np.array([], int)
                if rear_at_ts is None:
                    obs_note = "목표 차로 뒤 차 없음"
                elif rear_at_ts in order0:
                    r = int(np.flatnonzero(order0 == rear_at_ts)[0])
                    obs_note = ("막힌 시점에 보이던 뒤차 앞으로 끼어듦" if r == 0
                                else f"막힌 시점 뒤 {r + 1}번째 차 앞 (뒤 {r}대를 먼저 보냄; 관측 밖 틈)")
                elif rear_at_ts in order_a:
                    r = int(np.flatnonzero(order_a == rear_at_ts)[0])
                    obs_note = f"막힌 시점에 옆/앞에 있던 차({r + 1}번째) 뒤로 (감속해서 보냄)"
                else:
                    obs_note = "막힌 시점에 목표 차로에 없던 차 (나중에 들어온 차)"
        out["missed"].append({
            "token": bank.tokens[i], "situation": KO[TYPES[stype[i]]], "cause": causes[i]["cause"],
            "first_block_s": round(tb * cfg.dt, 1), "end_s": round(float(ep["length"][i]) * cfg.dt, 1),
            "solvable_from_start": from_start, "solvable_at_first_block": bool(succ[sel[k]]),
            "last_solvable_s": round(max(ok_times) * cfg.dt, 1) if ok_times else None,
            "policy_brake_share_5s": round(pol_brake, 2), "planner_brake_share_5s": None if pla_brake is None else round(pla_brake, 2),
            "policy_dv_5s": None if dv_pol is None else round(dv_pol, 1), "planner_dv_5s": None if dv_pla is None else round(dv_pla, 1),
            "planner_score": round(float(best.score[sel[k]]), 3), "gap_used": obs_note})

    # ---------------- (2) dangerous change the rule allowed
    dang = [i for i in fail if ep["danger"][i] > 0 and ep["collision"][i] == 0]
    Rd, _ = replay_record(bank, cfg, np.array(dang), act[dang], args.seed)
    dt_ = bank.c_dtype.cpu().numpy()
    kind = bank.c_kind.cpu().numpy()
    clen = bank.c_length.cpu().numpy()
    for k, i in enumerate(dang):
        lane = Rd["lane"][k]
        L = int(np.sum(~np.isnan(lane)))
        starts = np.flatnonzero(np.diff(lane[:L]) > 0) + 1
        worst = None
        for ts in starts:
            tgt = lane[ts]
            yt = ((int(bank.n_lanes[i]) - 1) / 2 * lw) - tgt * lw
            win = range(ts, min(ts + 40, L))
            for t in win:
                inl = (np.abs(Rd["cy"][k, t] - yt) < lw / 2 + 0.3) & (Rd["cp"][k, t] > 0.5)
                dx = Rd["cx"][k, t] - Rd["ex"][k, t]
                gap = np.abs(dx) - 0.5 * (cfg.veh.ego_l + clen[i])
                gap = np.where(inl, gap, np.inf)
                c = int(np.argmin(gap))
                if np.isfinite(gap[c]) and (worst is None or gap[c] < worst[0]):
                    worst = (float(gap[c]), int(ts), int(t), c, bool(dx[c] < 0))
        if worst is None:
            out["danger"].append({"token": bank.tokens[i], "situation": KO[TYPES[stype[i]]], "note": "대상 차량 못 찾음"})
            continue
        g, ts, tm, c, is_rear = worst
        v0c, vmc = float(Rd["cv"][k, ts, c]), float(Rd["cv"][k, tm, c])
        in_tgt_at_start = bool(abs(Rd["cy"][k, ts, c] - (((int(bank.n_lanes[i]) - 1) / 2 * lw) - lane[ts] * lw)) < lw / 2)
        gap0 = abs(float(Rd["cx"][k, ts, c] - Rd["ex"][k, ts])) - 0.5 * (cfg.veh.ego_l + float(clen[i, c]))
        rel0 = (v0c - float(Rd["ev"][k, ts])) * (1 if is_rear else -1)          # closing speed at start (+ = closing)
        pred = gap0 - rel0 * (tm - ts) * cfg.dt                                   # constant-speed prediction of the gap
        out["danger"].append({
            "token": bank.tokens[i], "situation": KO[TYPES[stype[i]]], "who": "뒤차" if is_rear else "앞차",
            "driver_type": DTYPE.get(int(dt_[i, c]), str(int(dt_[i, c]))), "kind": int(kind[i, c]),
            "in_target_lane_at_start": in_tgt_at_start, "lc_start_s": round(ts * cfg.dt, 1),
            "worst_after_s": round((tm - ts) * cfg.dt, 1), "gap_at_start": round(gap0, 1),
            "gap_pred_const_speed": round(pred, 1), "gap_actual_min": round(g, 1),
            "car_dv": round(vmc - v0c, 1), "ego_dv": round(float(Rd["ev"][k, tm] - Rd["ev"][k, ts]), 1)})

    stem = os.path.splitext(os.path.basename(args.model))[0]
    json.dump(out, open(f"runs/causes_{stem}.json", "w"), indent=1, ensure_ascii=False)
    M, Dg = out["missed"], out["danger"]
    with open(f"runs/causes_{stem}.md", "w") as f:
        f.write(f"# 실패 원인 검증: {stem} (test, seed {args.seed})\n\n## 1. 출구 놓침 / 시간 초과 ({len(M)}건)\n\n")
        f.write(f"- 처음부터 풀 수 있었음 (미래를 아는 플래너): {sum(m['solvable_from_start'] for m in M)}/{len(M)}\n")
        f.write(f"- 처음 막힌 시점에서도 풀 수 있었음: {sum(m['solvable_at_first_block'] for m in M)}/{len(M)}\n")
        sb = [m for m in M if m["solvable_at_first_block"]]
        if sb:
            f.write(f"- 그 경우 이후 5초 감속 비율: 정책 {np.mean([m['policy_brake_share_5s'] for m in sb]):.2f} vs "
                    f"플래너 {np.mean([m['planner_brake_share_5s'] for m in sb]):.2f}; 속도 변화 정책 "
                    f"{np.nanmean([m['policy_dv_5s'] if m['policy_dv_5s'] is not None else np.nan for m in sb]):+.1f} vs 플래너 "
                    f"{np.nanmean([m['planner_dv_5s'] if m['planner_dv_5s'] is not None else np.nan for m in sb]):+.1f} m/s\n")
        f.write("\n| token | 상황 | 원인 | 첫 막힘 [s] | 끝 [s] | 처음부터 | 막힌 시점 | 마지막으로 풀 수 있던 시각 [s] | 감속 비율 정책/플래너 | 속도 변화 정책/플래너 | 플래너가 쓴 틈 |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
        for m in M:
            f.write(f"| {m['token'][-5:]} | {m['situation']} | {m['cause']} | {m['first_block_s']} | {m['end_s']} | "
                    f"{'O' if m['solvable_from_start'] else 'X'} | {'O' if m['solvable_at_first_block'] else 'X'} | "
                    f"{m['last_solvable_s']} | {m['policy_brake_share_5s']}/{m['planner_brake_share_5s']} | "
                    f"{m['policy_dv_5s']}/{m['planner_dv_5s']} | {m['gap_used']} |\n")
        f.write(f"\n## 2. 규칙이 허용한 위험 차로 변경 ({len(Dg)}건)\n\n| token | 상황 | 대상 | 운전자 유형 | 시작 때 목표 차로에 있었나 | 시작 [s] | 최악까지 [s] | 시작 간격 [m] | 등속 예측 간격 | 실제 최소 간격 | 대상 속도 변화 | 자차 속도 변화 |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for d in Dg:
            if "note" in d:
                f.write(f"| {d['token'][-5:]} | {d['situation']} | {d['note']} |\n"); continue
            f.write(f"| {d['token'][-5:]} | {d['situation']} | {d['who']} | {d['driver_type']} | {'O' if d['in_target_lane_at_start'] else 'X (끼어듦)'} | "
                    f"{d['lc_start_s']} | {d['worst_after_s']} | {d['gap_at_start']} | {d['gap_pred_const_speed']} | {d['gap_actual_min']} | "
                    f"{d['car_dv']:+} | {d['ego_dv']:+} |\n")
    print(open(f"runs/causes_{stem}.md").read())


if __name__ == "__main__":
    main()
