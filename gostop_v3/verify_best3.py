"""Replay check for the merged expert set and for every source, scenario by scenario."""
import sys
import numpy as np, pandas as pd, torch
from gostop3.config import SimConfig
from gostop3.data import load_subset, read_split
from merge_experts import load_actions, replay

A_DIR, B_DIR = sys.argv[1], sys.argv[2]
cfg = SimConfig()
bank = load_subset("data", read_split("data/split.json"), "train", device="cuda" if torch.cuda.is_available() else "cpu")
S = bank.S
# 1) each source: replay score vs its saved per-scenario score
o = pd.read_csv("runs/planner_train_seed42_refined.csv")
a = pd.read_csv(f"{A_DIR}/results/per_episode_results.csv")
b = np.load(f"{B_DIR}/runs/expert_s42/expert.npz", allow_pickle=False)
src = {"ours": ("data/expert_train_seed42_refined.npz", o.score.values, o.success.values),
       "teamA": (f"{A_DIR}/dataset/expert_trajectories_seed42.npz", a.score.values, a.safe_success.values),
       "teamB": (f"{B_DIR}/runs/expert_s42/expert.npz", b["score"], b["success"])}
for k, (p, saved, succ) in src.items():
    r = replay(bank, cfg, 42, load_actions(p, bank.tokens))
    d = np.abs(r["score"] - saved)
    print(f"{k:<6} per-scenario score max|diff| {d.max():.2e}  mismatches(>1e-4) {int((d > 1e-4).sum())}  "
          f"success mismatches {int(((r['success'] > .5) != (succ > .5)).sum())}  blocked {int(r['blocked'].sum())}")
# 2) merged file: replay its actions, compare score and observations
z = np.load("data/expert_train_seed42_best3.npz", allow_pickle=False)
seqs = load_actions("data/expert_train_seed42_best3.npz", bank.tokens)
r, O, A = replay(bank, cfg, 42, seqs, record=True)
d = np.abs(r["score"] - z["score"])
print(f"merged: success {int((r['success'] > .5).sum())}/{S}  mean score {r['score'].mean():.6f} (saved {z['score'].mean():.6f})  "
      f"max|diff| {d.max():.2e}  collision {int(np.nansum(r['collision']))} danger {int(np.nansum(r['danger']))} "
      f"violation {int(np.nansum(r['violation']))}  blocked {int(r['blocked'].sum())}")
od, bad = 0.0, {}
for i in range(S):
    m = z["scen"] == i
    so = z["obs"][m][np.argsort(z["step"][m])]
    assert len(so) == len(O[i]), (i, len(so), len(O[i]))
    e = float(np.abs(so - O[i]).max()); od = max(od, e)
    if e > 1e-4: bad[str(z["source"][i])] = bad.get(str(z["source"][i]), 0) + 1
print(f"merged obs vs simulator obs: max|diff| {od:.2e}  scenarios with diff>1e-4 by source {bad or 0}  rows {len(z['act'])}")
