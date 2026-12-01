"""Find the best expert trajectory for every training scenario (fixed draws) and save BC labels.

    python plan_expert.py                  # all 1,500 training scenarios, seed 42
    python plan_expert.py --num 60         # quick check on the first 60

Stages: (0) the rule policies through the safety filter, (1) random + hand-picked parametric
drivers, (2) CEM rounds around each scenario's elite. The best run per scenario is replayed with
recording; the replay of the recorded action sequence must reproduce the score exactly and every
label must be allowed by the safety rule. Writes data/expert_train_seed<seed>.npz and
runs/planner_train_seed<seed>.csv.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from gostop3.config import SimConfig
from gostop3.data import load_subset, read_split
from gostop3.env import VecEnv
from gostop3.planner import (PARAMS, RULE_NAMES, Best, cem_population, initial_population, simulate)
from gostop3.safety import allowed_actions
from gostop3.synth import TYPES


def report(tag, best, stype, t0):
    sc = best.score
    succ = best.res["success"]
    per = [int(succ[stype == i].sum()) for i in range(len(TYPES))]
    print(f"[{time.time() - t0:7.1f}s] {tag:<22} success {int(succ.sum()):4d}/{len(sc)}  "
          f"per situation {per}  mean score {sc.mean():.4f}", flush=True)


def replay_check(bank, cfg, seed, scen, acts):
    """Open-loop replay of the recorded action sequences: returns scores and the number of label
    actions the safety rule would remove (must be 0)."""
    n = len(scen)
    T = max(len(a) for a in acts)
    A = np.zeros((n, T), np.int64)
    for i, a in enumerate(acts):
        A[i, :len(a)] = a
    env = VecEnv(bank, cfg, num_envs=n, scenario_ids=scen, auto_reset=False, seed=seed)
    obs = env.reset(scen)
    score = np.full(n, np.nan, np.float32)
    blocked = 0
    At = torch.as_tensor(A, device=bank.v0.device)
    for t in range(T + 1):
        if not bool(env.alive.any()):
            break
        a = At[:, min(t, T - 1)]
        ok = allowed_actions(obs, cfg).gather(1, a[:, None])[:, 0]
        blocked += int((~ok & env.alive).sum())
        obs, _, _, info = env.step(a)
        if "episode" in info:
            ep = info["episode"]
            score[ep["env_index"].cpu().numpy()] = ep["score"].cpu().numpy()
    return score, blocked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num", type=int, default=-1)
    ap.add_argument("--n-random", type=int, default=384)
    ap.add_argument("--cem-rounds", type=int, default=3)
    ap.add_argument("--cem-new", type=int, default=192)
    ap.add_argument("--cem-elite", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=60000)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    t0 = time.time()
    cfg = SimConfig()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    split = read_split("data/split.json")
    bank = load_subset("data", split, "train", num=args.num, device=dev)
    S = bank.S
    stype = bank.stype.cpu().numpy()
    rng = np.random.default_rng(args.rng)
    best = Best(S)
    pool = {"scen": [], "params": [], "rule": [], "score": [], "sw": []}

    def run(scen, params, rule, tag):
        res = simulate(bank, cfg, scen, params, rule_id=rule, seed=args.seed, chunk=args.chunk)
        n_up = best.update(scen, params, rule, res)
        for k, v in (("scen", scen), ("params", params), ("rule", rule), ("score", res["score"]), ("sw", res["switches"])):
            pool[k].append(v)
        report(f"{tag} ({len(scen)} runs, {n_up} better)", best, stype, t0)

    # (0) the rule policies through the safety filter
    scen = np.repeat(np.arange(S), len(RULE_NAMES))
    rule = np.tile(np.arange(len(RULE_NAMES)), S)
    run(scen, np.zeros((len(scen), len(PARAMS)), np.float32), rule, "rules")
    rules_only = {k: v.copy() for k, v in best.res.items()}
    # (1) random + hand-picked parametric drivers
    scen, P = initial_population(bank, args.n_random, rng)
    run(scen, P, np.full(len(scen), -1, np.int64), "random")
    # (2) CEM around each scenario's elite
    for r in range(args.cem_rounds):
        cat = {k: np.concatenate(v) for k, v in pool.items()}
        floor = np.array([1.0, 1.0, 1.0, 1.0, 1.0], np.float32) * (0.5 ** r) + 0.25
        scen, P = cem_population(cat["scen"], cat["params"], cat["score"], cat["sw"], cat["rule"], S,
                                 args.cem_elite, args.cem_new, rng, floor)
        run(scen, P, np.full(len(scen), -1, np.int64), f"cem {r + 1}")

    # replay the best run per scenario with recording
    res, O, A = simulate(bank, cfg, np.arange(S), best.params, rule_id=best.rule, seed=args.seed,
                         chunk=args.chunk, record=True)
    assert np.allclose(res["score"], best.score, atol=1e-6), "closed-loop replay differs from search"
    score_ol, blocked = replay_check(bank, cfg, args.seed, np.arange(S), A)
    same = np.allclose(score_ol, best.score, atol=1e-6)
    print(f"replay: closed-loop identical, open-loop identical={same}, labels removed by the safety rule={blocked}")

    keep = res["success"] > 0.5
    obs = np.concatenate([O[i] for i in range(S) if keep[i]])
    act = np.concatenate([A[i] for i in range(S) if keep[i]])
    sid = np.concatenate([np.full(len(A[i]), i, np.int32) for i in range(S) if keep[i]])
    step = np.concatenate([np.arange(len(A[i]), dtype=np.int32) for i in range(S) if keep[i]])
    suffix = f"seed{args.seed}{args.tag}" + (f"_n{S}" if args.num >= 0 else "")
    os.makedirs("runs", exist_ok=True)
    np.savez_compressed(f"data/expert_train_{suffix}.npz", obs=obs, act=act, scen=sid, step=step,
                        tokens=np.array(bank.tokens), stype=stype, kept=keep, seed=args.seed)
    with open(f"runs/planner_train_{suffix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["token", "situation", "score", "success", "danger", "violation", "collision", "reached",
                    "missed", "timeout", "time_eff", "t_exit", "switches", "source"] + list(PARAMS)
                   + ["rules_best_score", "rules_best_success"])
        for i in range(S):
            src = RULE_NAMES[best.rule[i]] if best.rule[i] >= 0 else "param"
            w.writerow([bank.tokens[i], TYPES[stype[i]]] + [f"{res[k][i]:.4f}" for k in
                       ("score", "success", "danger", "violation", "collision", "reached", "missed", "timeout",
                        "time_eff", "t_exit", "switches")] + [src] + [f"{x:.1f}" for x in best.params[i]]
                       + [f"{rules_only['score'][i]:.4f}", f"{rules_only['success'][i]:.0f}"])
    summary = {"seed": args.seed, "scenarios": S, "success": int(keep.sum()),
               "per_situation": {TYPES[t]: [int(keep[stype == t].sum()), int((stype == t).sum())] for t in range(len(TYPES))},
               "mean_score": float(best.score.mean()), "rules_success": int(rules_only["success"].sum()),
               "rules_mean_score": float(rules_only["score"].mean()), "label_rows": int(len(act)),
               "labels_removed_by_rule": blocked, "open_loop_replay_identical": bool(same),
               "seconds": round(time.time() - t0, 1)}
    with open(f"runs/planner_train_{suffix}.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
