"""Second pass: re-search the training scenarios whose best score is below a threshold with the
two-speed driver (tS, vA2), keeping whichever run is better, then re-record and re-check the labels.

    python plan_refine.py --base seed42 --below 0.99
"""
import argparse, csv, json, os, time
import numpy as np, torch
from gostop3.config import SimConfig
from gostop3.data import load_subset, read_split
from gostop3.planner import PARAMS, RULE_NAMES, NEVER, Best, cem_population, sample_uniform, simulate
from plan_expert import replay_check, report
from gostop3.synth import TYPES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="seed42")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--below", type=float, default=0.99)
    ap.add_argument("--n-random", type=int, default=1024)
    ap.add_argument("--cem-rounds", type=int, default=4)
    ap.add_argument("--cem-new", type=int, default=256)
    ap.add_argument("--cem-elite", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=60000)
    ap.add_argument("--out", default="seed42_refined")
    args = ap.parse_args()
    t0 = time.time()
    cfg = SimConfig()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = load_subset("data", read_split("data/split.json"), "train", device=dev)
    S, stype = bank.S, bank.stype.cpu().numpy()
    rows = list(csv.DictReader(open(f"runs/planner_train_{args.base}.csv")))
    assert [r["token"] for r in rows] == bank.tokens
    best = Best(S)
    for i, r in enumerate(rows):
        p = [float(r[k]) for k in PARAMS[:5]]
        best.params[i] = p + [NEVER, p[2]] if "tS" not in r else [float(r[k]) for k in PARAMS]
        best.rule[i] = RULE_NAMES.index(r["source"]) if r["source"] in RULE_NAMES else -1
    res0 = simulate(bank, cfg, np.arange(S), best.params, rule_id=best.rule, seed=args.seed, chunk=args.chunk)
    assert np.allclose(res0["score"], [float(r["score"]) for r in rows], atol=1e-4), "base does not reproduce"
    best.update(np.arange(S), best.params.copy(), best.rule.copy(), res0)
    report("base", best, stype, t0)
    target = np.nonzero(best.score < args.below)[0]
    print("re-searching", len(target), "scenarios", flush=True)
    rng = np.random.default_rng(1)
    pool = {"scen": [], "params": [], "rule": [], "score": [], "sw": []}

    def run(scen, P, tag):
        res = simulate(bank, cfg, scen, P, rule_id=np.full(len(scen), -1, np.int64), seed=args.seed, chunk=args.chunk)
        n_up = best.update(scen, P, np.full(len(scen), -1, np.int64), res)
        for k, v in (("scen", scen), ("params", P), ("rule", np.full(len(scen), -1, np.int64)), ("score", res["score"]), ("sw", res["switches"])):
            pool[k].append(v)
        report(f"{tag} ({len(scen)} runs, {n_up} better)", best, stype, t0)

    # seed the pool with the current best of each target (so CEM starts around it)
    pool["scen"].append(target); pool["params"].append(best.params[target]); pool["rule"].append(np.full(len(target), -1))
    pool["score"].append(best.score[target]); pool["sw"].append(best.sw[target])
    scen = np.repeat(target, args.n_random)
    P = sample_uniform(rng, len(scen))
    run(scen, P, "random-2speed")
    remap = {s: j for j, s in enumerate(target)}
    for r in range(args.cem_rounds):
        cat = {k: np.concatenate(v) for k, v in pool.items()}
        local = np.array([remap[s] for s in cat["scen"]])
        floor = np.ones(len(PARAMS), np.float32) * (0.5 ** r) + 0.25
        sc_l, P = cem_population(local, cat["params"], cat["score"], cat["sw"], cat["rule"], len(target),
                                 args.cem_elite, args.cem_new, rng, floor)
        run(target[sc_l], P, f"cem {r + 1}")

    res, O, A = simulate(bank, cfg, np.arange(S), best.params, rule_id=best.rule, seed=args.seed, chunk=args.chunk, record=True)
    assert np.allclose(res["score"], best.score, atol=1e-6)
    score_ol, blocked = replay_check(bank, cfg, args.seed, np.arange(S), A)
    same = bool(np.allclose(score_ol, best.score, atol=1e-6))
    print(f"replay: open-loop identical={same}, labels removed by the safety rule={blocked}")
    keep = res["success"] > 0.5
    idx = [i for i in range(S) if keep[i]]
    np.savez_compressed(f"data/expert_train_{args.out}.npz", obs=np.concatenate([O[i] for i in idx]),
                        act=np.concatenate([A[i] for i in idx]),
                        scen=np.concatenate([np.full(len(A[i]), i, np.int32) for i in idx]),
                        step=np.concatenate([np.arange(len(A[i]), dtype=np.int32) for i in idx]),
                        tokens=np.array(bank.tokens), stype=stype, kept=keep, seed=args.seed)
    with open(f"runs/planner_train_{args.out}.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = ("score", "success", "danger", "violation", "collision", "reached", "missed", "timeout", "time_eff", "t_exit", "switches")
        w.writerow(["token", "situation"] + list(keys) + ["source"] + list(PARAMS) + ["first_pass_score"])
        for i in range(S):
            src = RULE_NAMES[best.rule[i]] if best.rule[i] >= 0 else "param"
            w.writerow([bank.tokens[i], TYPES[stype[i]]] + [f"{res[k][i]:.4f}" for k in keys] + [src]
                       + [f"{x:.1f}" for x in best.params[i]] + [rows[i]["score"]])
    summ = {"seed": args.seed, "scenarios": S, "success": int(keep.sum()),
            "per_situation": {TYPES[t]: [int(keep[stype == t].sum()), int((stype == t).sum())] for t in range(len(TYPES))},
            "mean_score": float(best.score.mean()),
            "mean_score_per_situation": {TYPES[t]: round(float(best.score[stype == t].mean()), 4) for t in range(len(TYPES))},
            "label_rows": int(sum(len(A[i]) for i in idx)), "labels_removed_by_rule": blocked,
            "open_loop_replay_identical": same, "seconds": round(time.time() - t0, 1)}
    json.dump(summ, open(f"runs/planner_train_{args.out}.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
