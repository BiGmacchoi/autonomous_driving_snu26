"""Merge several expert-trajectory sets for the 1,500 training scenarios (seed 42) into one:
every source's action sequences are replayed in THIS simulator, and per scenario the best run is
kept (safe success, then score, then earlier exit, less hard braking, fewer action switches).

    python merge_experts.py --src ours=data/expert_train_seed42_refined.npz \
        --src teamA=<.../expert_trajectories_seed42.npz> --src teamB=<.../expert.npz>

Accepted formats (detected by keys): ours (act/scen/step), offsets (actions/offsets/tokens),
padded (actions (S, T) with -1 padding, tokens).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from gostop3.config import SimConfig
from gostop3.data import load_subset, read_split
from gostop3.env import VecEnv
from gostop3.safety import allowed_actions
from gostop3.synth import TYPES

KO = {"free": "A 원활", "jam": "B 정체", "accident": "C 사고 차로", "cctv": "D 단속 구간", "platoon": "E 저속 군집"}
KEYS = ("success", "score", "collision", "danger", "violation", "reached", "missed", "timeout",
        "time_eff", "t_exit", "length", "n_lc", "hard_brake")


def load_actions(path, tokens):
    z = np.load(path, allow_pickle=False)
    S = len(tokens)
    if "scen" in z.files:                                   # ours
        tok = list(z["tokens"])
        seqs = [None] * S
        for s in np.unique(z["scen"]):
            m = z["scen"] == s
            seqs[int(s)] = z["act"][m][np.argsort(z["step"][m])].astype(np.int64)
    elif "offsets" in z.files:                              # flat + offsets
        tok, o, a = list(z["tokens"]), z["offsets"], z["actions"]
        seqs = [a[o[i]:o[i + 1]].astype(np.int64) for i in range(len(tok))]
    else:                                                   # padded (S, T), -1 after the end
        tok, A = list(z["tokens"]), z["actions"]
        seqs = [A[i][A[i] >= 0].astype(np.int64) for i in range(len(tok))]
    assert tok == list(tokens), f"{path}: token order differs from the train bank"
    return seqs


def replay(bank, cfg, seed, seqs, record=False):
    """Open-loop replay of one action sequence per scenario (missing -> keep/brake forever).
    Returns metrics, blocked-label counts, action switches and (record) obs/act per scenario."""
    S = len(seqs)
    T = cfg.steps + 1
    A = np.zeros((S, T), np.int64)
    for i, a in enumerate(seqs):
        if a is not None and len(a):
            A[i, :len(a)] = a
            A[i, len(a):] = a[-1]
    env = VecEnv(bank, cfg, num_envs=S, scenario_ids=np.arange(S), auto_reset=False, seed=seed)
    obs = env.reset(np.arange(S))
    At = torch.as_tensor(A, device=bank.v0.device)
    out = {k: np.full(S, np.nan) for k in KEYS}
    blocked = np.zeros(S, np.int64)
    used = np.zeros(S, np.int64)
    O = []
    for t in range(T):
        if not bool(env.alive.any()):
            break
        a = At[:, t]
        live = env.alive.clone()
        ok = allowed_actions(obs, cfg).gather(1, a[:, None])[:, 0]
        blocked += (~ok & live).cpu().numpy()
        used += live.cpu().numpy()
        if record:
            O.append(obs.cpu().numpy())
        obs, _, _, info = env.step(a)
        if "episode" in info:
            ep = info["episode"]
            j = ep["env_index"].cpu().numpy()
            for k in KEYS:
                if k in ep:
                    out[k][j] = ep[k].cpu().numpy()
    sw = np.array([int((np.diff(A[i, :used[i]]) != 0).sum()) for i in range(S)])
    out["switches"] = sw
    out["blocked"] = blocked
    out["steps_used"] = used
    out["seq_len"] = np.array([0 if a is None else len(a) for a in seqs])
    if record:
        O = np.stack(O, 1)
        return out, [O[i, :used[i]] for i in range(S)], [A[i, :used[i]] for i in range(S)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True, help="name=path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="best3")
    args = ap.parse_args()
    cfg = SimConfig()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = load_subset("data", read_split("data/split.json"), "train", device=dev)
    S = bank.S
    stype = bank.stype.cpu().numpy()
    names, res, seqs_all = [], {}, {}
    for spec in args.src:
        name, path = spec.split("=", 1)
        seqs = load_actions(path, bank.tokens)
        r = replay(bank, cfg, args.seed, seqs)
        names.append(name); res[name] = r; seqs_all[name] = seqs
        safe = (r["success"] > 0.5) & (r["blocked"] == 0) & (r["seq_len"] >= r["steps_used"])
        print(f"{name:<8} success {int((r['success'] > 0.5).sum())}  safe+valid {int(safe.sum())}  "
              f"mean score {np.nanmean(r['score']):.4f}  blocked labels {int(r['blocked'].sum())}  "
              f"seq shorter than episode {int((r['seq_len'] < r['steps_used']).sum())}", flush=True)

    # per-scenario choice
    n = len(names)
    valid = np.stack([(res[k]["success"] > 0.5) & (res[k]["blocked"] == 0)
                      & (res[k]["seq_len"] >= res[k]["steps_used"]) for k in names], 1)
    score = np.stack([np.round(res[k]["score"], 6) for k in names], 1)
    tex = np.stack([res[k]["t_exit"] for k in names], 1)
    hb = np.stack([np.nan_to_num(res[k]["hard_brake"]) for k in names], 1)
    sw = np.stack([res[k]["switches"] for k in names], 1)
    choice = np.zeros(S, np.int64)
    for i in range(S):
        order = sorted(range(n), key=lambda j: (-int(valid[i, j]), -score[i, j], tex[i, j], hb[i, j], sw[i, j], j))
        choice[i] = order[0]
    seqs = [seqs_all[names[choice[i]]][i] for i in range(S)]
    fin, O, A = replay(bank, cfg, args.seed, seqs, record=True)
    best_sc = score[np.arange(S), choice]
    assert np.allclose(np.round(fin["score"], 6), best_sc, atol=1e-6)
    assert int(fin["blocked"].sum()) == 0
    keep = fin["success"] > 0.5

    # save BC data (same layout as data/expert_train_seed42*.npz)
    src_name = np.array([names[c] for c in choice])
    np.savez_compressed(f"data/expert_train_seed{args.seed}_{args.out}.npz",
                        obs=np.concatenate([O[i] for i in range(S) if keep[i]]).astype(np.float32),
                        act=np.concatenate([A[i] for i in range(S) if keep[i]]).astype(np.int8),
                        scen=np.concatenate([np.full(len(A[i]), i, np.int32) for i in range(S) if keep[i]]),
                        step=np.concatenate([np.arange(len(A[i]), dtype=np.int32) for i in range(S) if keep[i]]),
                        tokens=np.array(bank.tokens), stype=stype, kept=keep, source=src_name, seed=args.seed)

    # tables
    df = pd.DataFrame({"번호": np.arange(S), "token": bank.tokens, "상황": [KO[TYPES[t]] for t in stype]})
    for k in names:
        df[f"{k} 성공"] = (res[k]["success"] > 0.5).astype(int)
        df[f"{k} 점수"] = np.round(res[k]["score"], 4)
        df[f"{k} 출구 [s]"] = np.round(res[k]["t_exit"], 1)
    df["선택"] = src_name
    df["최종 성공"] = keep.astype(int)
    df["최종 점수"] = np.round(fin["score"], 4)
    df["최종 출구 [s]"] = np.round(fin["t_exit"], 1)
    df["최고와 같은 점수의 출처"] = [",".join(names[j] for j in range(n) if valid[i, j] and score[i, j] >= best_sc[i] - 1e-6)
                           for i in range(S)]
    rows = []
    for t, tn in enumerate(list(TYPES) + ["all"]):
        m = np.ones(S, bool) if tn == "all" else stype == t
        row = {"상황": KO.get(tn, "전체"), "시나리오": int(m.sum())}
        for k in names:
            row[f"{k} 성공"] = int((res[k]["success"][m] > 0.5).sum())
            row[f"{k} 평균 점수"] = round(float(np.nanmean(res[k]["score"][m])), 4)
        row["최종 성공"] = int(keep[m].sum())
        row["최종 평균 점수"] = round(float(fin["score"][m].mean()), 4)
        row["최종 0.99 이상"] = int((fin["score"][m] >= 0.99).sum())
        for k in names:
            row[f"선택: {k}"] = int((choice[m] == names.index(k)).sum())
        row["단독 최고 (다른 출처보다 높음)"] = ", ".join(
            f"{k} {int(((choice == j) & m & (np.sum(score >= best_sc[:, None] - 1e-6, 1) == 1)).sum())}"
            for j, k in enumerate(names))
        rows.append(row)
    summ = pd.DataFrame(rows)
    print(summ.to_string(index=False))
    os.makedirs("runs", exist_ok=True)
    df.to_csv(f"runs/expert_train_seed{args.seed}_{args.out}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(f"runs/expert_train_seed{args.seed}_{args.out}.xlsx", engine="openpyxl") as w:
        summ.to_excel(w, "상황별 요약", index=False)
        df.to_excel(w, "시나리오별 비교", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2" if ws.title == "상황별 요약" else "D2"
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = max(9, min(28, len(str(col[0].value)) * 1.6 + 2))
    meta = {"seed": args.seed, "sources": dict(s.split("=", 1) for s in args.src), "scenarios": S,
            "success": int(keep.sum()), "mean_score": float(fin["score"].mean()),
            "choice_counts": {k: int((choice == j).sum()) for j, k in enumerate(names)},
            "label_rows": int(sum(len(A[i]) for i in range(S) if keep[i])), "labels_blocked": int(fin["blocked"].sum()),
            "selection": "safe success & 0 blocked labels, then score, earlier exit, less hard braking, fewer switches, source order"}
    json.dump(meta, open(f"runs/expert_train_seed{args.seed}_{args.out}.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
