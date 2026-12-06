"""Failure analysis of a trained policy (+ safety rule) on the test set, step by step.

    python analyze_failures.py --model runs/ppo_bc_dagger_r2.pt [--gifs]

Re-runs the gate evaluation (test 500, seed 0, as ``lab.py compare``) while recording every step:
ego x / lane / speed, the policy's own choice, the rule's mask and whether it overrode the policy.
Each failure gets a cause label:

  missed / never asked     the policy never requested a right change while a right lane existed
  missed / blocked         the policy asked, but the rule removed the change every time it asked
  missed / too late        the last needed change started too late to finish before the exit
  danger / allowed change  a change the rule allowed (constant-speed check) turned dangerous
  collision                contact; who was behind/ahead and whether the ego was changing lanes
Writes runs/failures_<model>.csv and .md (+ GIFs in runs/failure_gifs_<model>/ with --gifs).
"""
import argparse
import json
import os

import numpy as np
import torch

from gostop3.config import SimConfig
from gostop3.data import load_subset, read_split
from gostop3.env import VecEnv
from gostop3.ppo import ActorCritic
from gostop3.safety import allowed_actions, masked_logits
from gostop3.synth import TYPES

KO = {"free": "A 원활", "jam": "B 정체", "accident": "C 사고", "cctv": "D 단속", "platoon": "E 군집"}


def record(model, bank, cfg, seed, rule=True):
    S = bank.S
    env = VecEnv(bank, cfg, num_envs=S, scenario_ids=np.arange(S), auto_reset=False, seed=seed)
    obs = env.reset(np.arange(S))
    T = cfg.steps + 1
    keys = ("x", "lane", "lc", "v", "want", "act", "ok_right", "fgap")
    R = {k: np.full((S, T), np.nan, np.float32) for k in keys}
    ep = {}
    for t in range(T):
        if not bool(env.alive.any()):
            break
        with torch.no_grad():
            logits = model.actor(obs)
            ok = allowed_actions(obs, cfg)
            want = logits.argmax(-1)
            a = masked_logits(logits, ok).argmax(-1) if rule else want
        live = env.alive.cpu().numpy()
        fg, _ = env.ego_lead()
        for k, v in (("x", env.x), ("lane", env.lane), ("lc", env.lc_active), ("v", env.v), ("want", want),
                     ("act", a), ("ok_right", ok[:, 3:6].any(1)), ("fgap", fg)):
            R[k][live, t] = v.float().cpu().numpy()[live]
        if rule:
            env.acc["interventions"] += ((a != want) & env.alive).to(torch.float32)
        obs, _, _, info = env.step(a)
        if "episode" in info:
            e = info["episode"]
            j = e["env_index"].cpu().numpy()
            for k, v in e.items():
                if k == "env_index":
                    continue
                ep.setdefault(k, np.full(S, np.nan))[j] = v.cpu().numpy()
    return R, ep


def cause(i, R, ep, bank, cfg):
    L = int(ep["length"][i])
    lane, lc, want, act, okr, x, v = (R[k][i, :L] for k in ("lane", "lc", "want", "act", "ok_right", "x", "v"))
    right = int(bank.n_lanes[i]) - 1
    asked = (want // 3 == 1) & (lc < 0.5) & (lane < right)
    blocked = asked & (act // 3 != 1)
    starts = np.flatnonzero((act // 3 == 1) & (lc < 0.5) & (lane < right))
    first_ask = float(np.flatnonzero(asked)[0] * cfg.dt) if asked.any() else None
    info = {"final_lane": int(lane[-1]), "lanes_left": right - int(lane[-1]), "asked_steps": int(asked.sum()),
            "blocked_steps": int(blocked.sum()), "first_ask_s": first_ask,
            "lc_starts_s": [round(float(s * cfg.dt), 1) for s in starts],
            "x_end": round(float(x[-1]), 1), "v_end": round(float(v[-1]), 1),
            "interventions": int(ep["interventions"][i])}
    if ep["collision"][i] > 0:
        changing = bool(lc[-3:].max() > 0.5) if L >= 3 else False
        info["cause"] = "충돌 / 차로 변경 중" if changing else "충돌 / 차로 유지 중"
    elif ep["danger"][i] > 0:
        info["cause"] = "위험 차로 변경 / 규칙이 허용한 변경"
    elif ep["violation"][i] > 0:
        info["cause"] = "단속 위반"
    elif ep["missed"][i] > 0 or ep["timeout"][i] > 0:
        tag = "출구 놓침" if ep["missed"][i] > 0 else "시간 초과"
        if not asked.any():
            info["cause"] = f"{tag} / 변경 요청 안 함"
        elif blocked.sum() == asked.sum():
            info["cause"] = f"{tag} / 요청했지만 규칙이 전부 막음"
        elif info["lanes_left"] > 0:
            info["cause"] = f"{tag} / 요청이 늦거나 대부분 막힘"
        else:
            info["cause"] = f"{tag} / 차선은 도착, 정착 전 통과"
    else:
        info["cause"] = "기타"
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo_bc_dagger_r2.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset", default="test")
    ap.add_argument("--norule", action="store_true", help="evaluate without the rule (diagnostic)")
    ap.add_argument("--gifs", action="store_true")
    ap.add_argument("--device", default="cpu",
                    help="cpu (default), as in lab.py compare; on cuda, near-tied actions can differ")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    model, ck = ActorCritic.load(args.model, device=dev)
    model.eval()
    cfg = SimConfig.from_dict(ck["sim_cfg"])
    bank = load_subset("data", read_split("data/split.json"), args.subset, device=dev)
    stype = bank.stype.cpu().numpy()
    R, ep = record(model, bank, cfg, args.seed, rule=not args.norule)
    S = bank.S
    fail = np.flatnonzero(ep["success"] < 0.5)
    print(f"{args.model} on {args.subset} ({S}), seed {args.seed}, rule {'off' if args.norule else 'on'}: "
          f"success {int(ep['success'].sum())}, score {ep['score'].mean():.4f}, failures {len(fail)}")
    rows = []
    for i in fail:
        c = cause(i, R, ep, bank, cfg)
        rows.append({"token": bank.tokens[i], "situation": KO[TYPES[stype[i]]], "lanes": int(bank.n_lanes[i]),
                     "score": round(float(ep["score"][i]), 3), "reached": int(ep["reached"][i]), **c})
    import collections
    cnt = collections.Counter((r["situation"], r["cause"]) for r in rows)
    by_cause = collections.Counter(r["cause"] for r in rows)
    stem = os.path.splitext(os.path.basename(args.model))[0] + ("_norule" if args.norule else "")
    import csv
    with open(f"runs/failures_{stem}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(f"runs/failures_{stem}.md", "w") as f:
        f.write(f"# {stem}: {args.subset} {S}, seed {args.seed}\n\n성공 {int(ep['success'].sum())}/{S}, "
                f"점수 {ep['score'].mean():.4f}, 실패 {len(fail)}\n\n| 원인 | 개수 |\n|---|---|\n")
        for k, n in by_cause.most_common():
            f.write(f"| {k} | {n} |\n")
        f.write("\n| 상황 | 원인 | 개수 |\n|---|---|---|\n")
        for (s, k), n in sorted(cnt.items()):
            f.write(f"| {s} | {k} | {n} |\n")
        f.write("\n| token | 상황 | 원인 | 점수 | 최종 차로 남음 | 요청 스텝 | 막힌 스텝 | 첫 요청 [s] | 변경 시작 [s] |\n"
                "|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['token'][-5:]} | {r['situation']} | {r['cause']} | {r['score']} | {r['lanes_left']} | "
                    f"{r['asked_steps']} | {r['blocked_steps']} | {r['first_ask_s']} | {r['lc_starts_s']} |\n")
    for k, n in by_cause.most_common():
        print(f"  {n:3d}  {k}")
    print(f"saved runs/failures_{stem}.csv / .md")
    if args.gifs:
        from gostop3.render_pretty import render
        from gostop3.safety import shielded_policy
        from gostop3.rollout import torch_policy
        out = f"runs/failure_gifs_{stem}"
        os.makedirs(out, exist_ok=True)
        pol = torch_policy(model) if args.norule else shielded_policy(model, cfg)
        for r in rows:
            i = bank.tokens.index(r["token"])
            name = f"{TYPES[stype[i]]}_{r['cause'].replace(' / ', '-').replace(' ', '')}_{r['token'][-5:]}.gif"
            render(bank, cfg, {"ours": pol}, i, os.path.join(out, name), seed=args.seed,
                   header=f"{r['situation']} · {r['token']} · {r['cause']} · 점수 {r['score']}",
                   labels={"ours": "PPO(BC+DAgger) + 규칙"})
        print("gifs ->", out)


if __name__ == "__main__":
    main()
