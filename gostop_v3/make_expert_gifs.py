"""One GIF per situation: the planner's expert trajectory (top) next to the control group (bottom),
on the training scenario with the best expert score (ties: the one the rule policies did worst on).

    python make_expert_gifs.py --data seed42_refined --seed 42
"""
import argparse, csv, os
import numpy as np, torch
from gostop3.config import SimConfig
from gostop3.data import load_subset, read_split
from gostop3.policies import RULES
from gostop3.synth import TYPES
from gostop3.render_pretty import render

KO = {"free": "A 원활", "jam": "B 정체", "accident": "C 사고 차로", "cctv": "D 단속 구간", "platoon": "E 저속 군집"}

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="seed42_refined")
ap.add_argument("--first", default="seed42")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="runs/expert_gifs")
ap.add_argument("--only", default="")
args = ap.parse_args()
cfg = SimConfig()
bank = load_subset("data", read_split("data/split.json"), "train", device="cpu")
z = np.load(f"data/expert_train_{args.data}.npz")
rows = list(csv.DictReader(open(f"runs/planner_train_{args.data}.csv")))
first = {r["token"]: r for r in csv.DictReader(open(f"runs/planner_train_{args.first}.csv"))}
acts = {}
for s in np.unique(z["scen"]):
    m = z["scen"] == s
    acts[int(s)] = torch.as_tensor(z["act"][m][np.argsort(z["step"][m])].astype(np.int64))


def expert_for(sc):
    seq = acts[sc]
    def fn(obs, env):
        t = int(env.t[0])
        return seq[min(t, len(seq) - 1)].reshape(1)
    fn.__name__ = "정답 궤적 (플래너)"
    return fn


os.makedirs(args.out, exist_ok=True)
for t, name in enumerate(TYPES):
    if args.only and name != args.only:
        continue
    cand = [i for i, r in enumerate(rows) if r["situation"] == name and float(r["success"]) > 0.5]
    top = max(float(rows[i]["score"]) for i in cand)
    tied = [i for i in cand if float(rows[i]["score"]) >= top - 1e-3]
    sc = min(tied, key=lambda i: float(first[rows[i]["token"]]["rules_best_score"]))
    r = rows[sc]
    header = (f"{KO[name]} · {r['token']} · 정답 궤적 점수 {float(r['score']):.3f} (출구 {float(r['t_exit']):.1f} s)"
              f" · 자차 출발 {float(bank.v0[sc]):.1f} m/s · seed {args.seed}")
    out = os.path.join(args.out, f"{name}_{r['token']}.gif")
    pols = {"정답 궤적 (플래너)": expert_for(sc), "current_gap": RULES["current_gap"]}
    render(bank, cfg, pols, sc, out, header=header, seed=args.seed,
           labels={"current_gap": "대조군 (current_gap)"})
    print(KO[name], r["token"], "score", r["score"], "->", out, flush=True)
