"""Pick, per training scenario, the best of three expert sets using their saved result files only
(no simulation). Order: safe success, score, earlier exit, fewer lane changes, source order.

    python select_best_expert.py --a <teamA dir> --b <teamB dir>
"""
import argparse, json
import numpy as np, pandas as pd

KO = {"free": "A 원활", "jam": "B 정체", "accident": "C 사고 차로", "cctv": "D 단속 구간", "platoon": "E 저속 군집"}
ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--out", default="best3")
args = ap.parse_args()

# --- results
o = pd.read_csv("runs/planner_train_seed42_refined.csv")
a = pd.read_csv(f"{args.a}/results/per_episode_results.csv")
be = np.load(f"{args.b}/runs/expert_s42/expert.npz", allow_pickle=False)
tok = list(o["token"]); S = len(tok)
assert list(a["token"]) == tok and list(be["tokens"]) == tok
safe = lambda s, c, d, v: (s > 0.5) & (c == 0) & (d == 0) & (v == 0)
R = {
 "ours":  dict(ok=safe(o.success, o.collision, o.danger, o.violation).values, score=o.score.values, t=o.t_exit.values, lc=o.n_lc.values if "n_lc" in o else np.full(S, 2.0)),
 "teamA": dict(ok=safe(a.safe_success, a.collision, a.dangerous_lane_change, a.violation).values, score=a.score.values, t=a.exit_time_s.values, lc=a.lane_changes.values),
 "teamB": dict(ok=safe(be["success"], be["collision"], be["danger"], be["violation"]), score=be["score"], t=be["t_exit"], lc=be["n_lc"]),
}
names = list(R)
order = ["teamA", "teamB", "ours"]          # last tie-break only
ok = np.stack([R[k]["ok"] for k in names], 1)
sc = np.stack([np.round(R[k]["score"].astype(float), 6) for k in names], 1)
tx = np.stack([np.nan_to_num(R[k]["t"].astype(float), nan=1e9) for k in names], 1)
lc = np.stack([R[k]["lc"].astype(float) for k in names], 1)
choice = np.array([min(range(3), key=lambda j: (-int(ok[i, j]), -sc[i, j], tx[i, j], lc[i, j], order.index(names[j]))) for i in range(S)])
I = np.arange(S); best = sc[I, choice]
src = np.array([names[c] for c in choice])

# --- BC rows from each source's saved obs/actions
oz = np.load("data/expert_train_seed42_refined.npz", allow_pickle=False)
az = np.load(f"{args.a}/dataset/expert_trajectories_seed42.npz", allow_pickle=False)
bz = np.load(f"{args.b}/runs/expert_s42/bc_data.npz", allow_pickle=False)
def rows(name, i):
    if name == "ours":
        m = oz["scen"] == i; k = np.argsort(oz["step"][m]); return oz["obs"][m][k], oz["act"][m][k]
    if name == "teamA":
        s, e = az["offsets"][i], az["offsets"][i + 1]; return az["obs"][s:e], az["actions"][s:e]
    m = bz["scenario"] == i; k = np.argsort(bz["step"][m]); return bz["obs"][m][k], bz["action"][m][k]
keep = ok[I, choice]
OB, AC, SC, ST = [], [], [], []
for i in range(S):
    if not keep[i]: continue
    ob, ac = rows(src[i], i)
    full = be["actions"][i] if src[i] == "teamB" else None
    if full is not None: assert np.array_equal(ac, full[full >= 0][:len(ac)]) and len(ac) == int((full >= 0).sum())
    OB.append(ob.astype(np.float32)); AC.append(ac.astype(np.int8))
    SC.append(np.full(len(ac), i, np.int32)); ST.append(np.arange(len(ac), dtype=np.int32))
stype = o.situation.values
np.savez_compressed(f"data/expert_train_seed42_{args.out}.npz", obs=np.concatenate(OB), act=np.concatenate(AC),
                    scen=np.concatenate(SC), step=np.concatenate(ST), tokens=np.array(tok), stype=stype.astype(str),
                    kept=keep, source=src, score=best, seed=42)

# --- tables
df = pd.DataFrame({"번호": I, "token": tok, "상황": [KO[s] for s in stype]})
for j, k in enumerate(names):
    df[f"{k} 성공"] = ok[:, j].astype(int); df[f"{k} 점수"] = sc[:, j].round(4); df[f"{k} 출구 [s]"] = tx[:, j].round(1)
df["선택"] = src; df["최종 점수"] = best.round(4); df["최종 출구 [s]"] = tx[I, choice].round(1)
top = ok & (sc >= best[:, None] - 1e-6)
df["최고 점수 공동 보유"] = [",".join(names[j] for j in range(3) if top[i, j]) for i in range(S)]
summ = []
for t in list(KO) + ["all"]:
    m = np.ones(S, bool) if t == "all" else stype == t
    r = {"상황": KO.get(t, "전체"), "시나리오": int(m.sum())}
    for j, k in enumerate(names):
        r[f"{k} 성공"] = int(ok[m, j].sum()); r[f"{k} 평균"] = round(float(sc[m, j].mean()), 4)
    r["최종 성공"] = int(keep[m].sum()); r["최종 평균"] = round(float(best[m].mean()), 4)
    r["최종 0.99 이상"] = int((best[m] >= 0.99).sum()); r["최종 최저"] = round(float(best[m].min()), 4)
    for j, k in enumerate(names):
        r[f"{k} 단독 최고"] = int((m & top[:, j] & (top.sum(1) == 1)).sum())
    r["공동 최고"] = int((m & (top.sum(1) > 1)).sum())
    for j, k in enumerate(names):
        r[f"선택 {k}"] = int((m & (choice == j)).sum())
    summ.append(r)
summ = pd.DataFrame(summ)
pd.set_option("display.width", 250); print(summ.to_string(index=False))
df.to_csv(f"runs/expert_train_seed42_{args.out}.csv", index=False, encoding="utf-8-sig")
with pd.ExcelWriter(f"runs/expert_train_seed42_{args.out}.xlsx", engine="openpyxl") as w:
    summ.to_excel(w, sheet_name="상황별 요약", index=False); df.to_excel(w, sheet_name="시나리오별 비교", index=False)
    for ws in w.book.worksheets:
        ws.freeze_panes = "B2" if ws.title == "상황별 요약" else "D2"
        for col in ws.columns: ws.column_dimensions[col[0].column_letter].width = max(9, len(str(col[0].value)) * 1.5 + 2)
meta = {"success": int(keep.sum()), "mean_score": float(best.mean()), "label_rows": int(sum(len(x) for x in AC)),
        "choice": {k: int((choice == j).sum()) for j, k in enumerate(names)},
        "selection": "safe success, score, earlier exit, fewer lane changes, then teamA>teamB>ours"}
json.dump(meta, open(f"runs/expert_train_seed42_{args.out}.json", "w"), indent=1); print(meta)
