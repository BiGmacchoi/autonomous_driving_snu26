"""Training plan step 2: behaviour cloning on the expert trajectories + DAgger, with the safety rule
(mask) on in training, DAgger roll-outs and evaluation. Everything at traffic seed 42.

    python bc_dagger.py                         # BC, then up to 3 DAgger rounds
    python bc_dagger.py --rounds 0              # BC only

* Data: data/expert_train_seed42_best3.npz (best of three expert sets, 1,500 scenarios).
* Split by scenario: 30 per situation (150) held out for validation, 1,350 for training.
* BC: cross-entropy on masked logits (the actions the safety rule removes get -1e9), trained until
  the validation closed-loop score (policy + rule, greedy, seed 42) has not improved for
  ``--patience`` evaluations; the best checkpoint is kept.
* DAgger round: the current policy drives the 1,350 training scenarios (seed 42). On every
  scenario where it scores below the expert by more than ``--gap`` (or fails), the planner takes over
  from the student's own state every ``--every`` steps (the world is deterministic, so replaying the
  student's actions reproduces that state), searches the best continuation, and its first ``--seg``
  steps (observations + actions, all allowed by the rule) are added to the data. The policy is then
  retrained from scratch on the aggregate. Rounds stop early when validation does not improve.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from gostop3.config import SimConfig
from gostop3.data import load_subset, read_split
from gostop3.env import VecEnv
from gostop3.planner import (HIGH, LOW, NEVER, PARAMS, RULE_NAMES, Best, cem_population, quantize,
                             sample_uniform, simulate)
from gostop3.ppo import ActorCritic
from gostop3.rollout import run_episodes, torch_policy
from gostop3.safety import allowed_actions, masked_logits, shielded_policy
from gostop3.synth import TYPES

SEED = 42
MASK = True       # False with --no-mask (ablation)
T0 = time.time()


def log(msg, fh=None):
    line = f"[{time.time() - T0:7.0f}s] {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n"); fh.flush()


# ------------------------------------------------------------------ data
def split_ids(stype, n_val, seed=0):
    rng = np.random.default_rng(seed)
    val = np.concatenate([rng.choice(np.flatnonzero(stype == t), n_val, replace=False) for t in range(len(TYPES))])
    val = np.sort(val)
    tr = np.setdiff1d(np.arange(len(stype)), val)
    return tr, val


def mask_of(X, cfg, dev):
    out = []
    for i in range(0, len(X), 200000):
        out.append(allowed_actions(X[i:i + 200000].to(dev), cfg))
    return torch.cat(out)


# ------------------------------------------------------------------ evaluation
def evaluate(model, bank, cfg, ids, seeds):
    fn = shielded_policy(model, cfg) if MASK else torch_policy(model)
    out = {}
    for s in seeds:
        r = run_episodes(bank, fn, ids, cfg, seed=s)
        out[s] = {k: float(np.nanmean(r[k])) for k in ("success", "score", "collision", "danger", "violation",
                                                       "missed", "timeout", "time_eff", "interventions")}
        out[s]["score_vec"] = r["score"]
    return out


# ------------------------------------------------------------------ BC
def train_bc(X, Y, OK, cfg, bank, val_ids, args, fh, tag):
    dev = X.device
    torch.manual_seed(args.torch_seed)
    model = ActorCritic.for_cfg(cfg, hidden=args.hidden, layers=args.layers).to(dev)
    opt = torch.optim.Adam(model.actor.parameters(), lr=args.lr)
    n = len(X)
    lc = Y >= 3
    best = (-1.0, None, -1)
    bad = 0
    hist = []
    for ep in range(1, args.max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, args.batch):
            j = perm[i:i + args.batch]
            logits = masked_logits(model.actor(X[j]), OK[j])
            loss = F.cross_entropy(logits, Y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(j)
        if ep % args.eval_every:
            continue
        model.eval()
        with torch.no_grad():
            pred = torch.cat([masked_logits(model.actor(X[i:i + 65536]), OK[i:i + 65536]).argmax(-1)
                              for i in range(0, n, 65536)])
        acc = float((pred == Y).float().mean())
        acc_lc = float((pred[lc] == Y[lc]).float().mean()) if bool(lc.any()) else float("nan")
        ev = evaluate(model, bank, cfg, val_ids, [SEED])[SEED]
        hist.append({"epoch": ep, "loss": tot / n, "acc": acc, "acc_lc": acc_lc,
                     "val_success": ev["success"], "val_score": ev["score"]})
        improved = ev["score"] > best[0] + args.min_delta
        if improved:
            best = (ev["score"], {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
        log(f"{tag} epoch {ep:3d}  loss {tot / n:.4f}  acc {acc:.4f}  acc(lane change) {acc_lc:.3f}  "
            f"val success {ev['success'] * len(val_ids):.0f}/{len(val_ids)}  val score {ev['score']:.4f}"
            f"{'  *' if improved else ''}", fh)
        if bad >= args.patience:
            break
    model.load_state_dict(best[1])
    model.eval()
    log(f"{tag} saturated: best val score {best[0]:.4f} at epoch {best[2]}", fh)
    return model, hist, best[2]


# ------------------------------------------------------------------ DAgger
def student_rollout(model, bank, cfg, ids):
    env = VecEnv(bank, cfg, num_envs=len(ids), scenario_ids=ids, auto_reset=False, seed=SEED)
    obs = env.reset(ids)
    n = len(ids)
    T = cfg.steps + 1
    A = torch.zeros(n, T, dtype=torch.long, device=obs.device)
    V = torch.zeros(n, T, device=obs.device)
    res = {k: np.full(n, np.nan) for k in ("success", "score", "length")}
    for t in range(T):
        if not bool(env.alive.any()):
            break
        with torch.no_grad():
            lg = model.actor(obs)
            a = (masked_logits(lg, allowed_actions(obs, cfg)) if MASK else lg).argmax(-1)
        A[:, t] = a
        V[:, t] = env.v
        obs, _, _, info = env.step(a)
        if "episode" in info:
            ep = info["episode"]
            j = ep["env_index"].cpu().numpy()
            for k in res:
                res[k][j] = ep[k].cpu().numpy()
    return A, V, res


def dagger_labels(model, bank, cfg, ids, expert_score, args, fh):
    A, V, res = student_rollout(model, bank, cfg, ids)
    gap = expert_score[ids] - res["score"]
    pick = (res["success"] < 0.5) | (gap > args.gap)
    log(f"DAgger: student on {len(ids)} training scenarios: success {int(res['success'].sum())}, "
        f"mean score {res['score'].mean():.4f} (expert {expert_score[ids].mean():.4f}); "
        f"relabel {int(pick.sum())} scenarios", fh)
    g_scen, g_t0, g_row = [], [], []
    for r in np.flatnonzero(pick):
        L = int(res["length"][r])
        for t0 in range(args.every, max(L - 5, args.every), args.every):
            g_scen.append(ids[r]); g_t0.append(t0); g_row.append(r)
    G = len(g_scen)
    if G == 0:
        return None, res
    g_scen, g_t0, g_row = np.array(g_scen), np.array(g_t0), np.array(g_row)
    PA = A[torch.as_tensor(g_row, device=A.device)]
    v_now = V[torch.as_tensor(g_row, device=A.device), torch.as_tensor(g_t0, device=A.device)].cpu().numpy()
    log(f"DAgger: {G} take-over points", fh)
    rng = np.random.default_rng(args.rng + 7919 * args.round)
    best = Best(G)
    pool = {"scen": [], "params": [], "rule": [], "score": [], "sw": []}

    def run(grp, P, rule):
        res_c = simulate(bank, cfg, g_scen[grp], P, rule_id=rule, seed=SEED, chunk=args.chunk,
                         prefix=(PA, grp, g_t0))
        best.update(grp, P, rule, res_c)
        for k, v in (("scen", grp), ("params", P), ("rule", rule), ("score", res_c["score"]), ("sw", res_c["switches"])):
            pool[k].append(v)

    # rules
    grp = np.repeat(np.arange(G), len(RULE_NAMES))
    run(grp, np.zeros((len(grp), len(PARAMS)), np.float32), np.tile(np.arange(len(RULE_NAMES)), G))
    # designs + random
    D, Dg = [], []
    for g in range(G):
        for t1 in (0.0, 1.0, 3.0):
            for d2 in (0.0, 1.0):
                for v in (v_now[g], 8.0, 14.0, 22.0):
                    D.append([t1, d2, v, v, 22.0, NEVER, v]); Dg.append(g)
    P = np.concatenate([quantize(np.array(D, np.float32)), sample_uniform(rng, G * args.n_random)])
    grp = np.concatenate([np.array(Dg), np.repeat(np.arange(G), args.n_random)])
    run(grp, P, np.full(len(grp), -1, np.int64))
    log(f"DAgger: random done, safe success at {int((best.res['success'] > 0.5).sum())}/{G} points, "
        f"mean best score {best.score.mean():.4f}", fh)
    for c in range(args.cem_rounds):
        cat = {k: np.concatenate(v) for k, v in pool.items()}
        floor = np.ones(len(PARAMS), np.float32) * (0.5 ** c) + 0.25
        grp, P = cem_population(cat["scen"], cat["params"], cat["score"], cat["sw"], cat["rule"], G,
                                args.cem_elite, args.cem_new, rng, floor)
        run(grp, P, np.full(len(grp), -1, np.int64))
        log(f"DAgger: CEM {c + 1}: mean best score {best.score.mean():.4f}", fh)
    # record the best continuation and keep ``seg`` steps from the take-over point
    out, O, Aa = simulate(bank, cfg, g_scen, best.params, rule_id=best.rule, seed=SEED, chunk=args.chunk,
                          record=True, prefix=(PA, np.arange(G), g_t0))
    assert np.allclose(out["score"], best.score, atol=1e-6)
    ok = (out["success"] > 0.5) & (out["collision"] == 0) & (out["danger"] == 0) & (out["violation"] == 0)
    obs, act, sc = [], [], []
    for g in np.flatnonzero(ok):
        t0 = g_t0[g]
        o, a = O[g][t0:t0 + args.seg], Aa[g][t0:t0 + args.seg]
        obs.append(o); act.append(a); sc.append(np.full(len(a), g_scen[g], np.int32))
    lab = {"obs": np.concatenate(obs), "act": np.concatenate(act).astype(np.int64), "scen": np.concatenate(sc)}
    # sanity: every label is allowed by the rule
    okm = allowed_actions(torch.as_tensor(lab["obs"], device=A.device), cfg)
    blocked = int((~okm.gather(1, torch.as_tensor(lab["act"], device=A.device)[:, None])).sum())
    improved = float((out["score"][ok] - res["score"][g_row[ok]]).mean()) if ok.any() else float("nan")
    log(f"DAgger: {int(ok.sum())}/{G} take-over points with a safe success; planner beats the student "
        f"there by {improved:+.4f} on average; {len(lab['act'])} new rows; labels blocked by the rule {blocked}", fh)
    assert blocked == 0
    return lab, res


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/expert_train_seed42_best3.npz")
    ap.add_argument("--out", default="runs/bc_dagger")
    ap.add_argument("--n-val", type=int, default=30, help="validation scenarios per situation")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gap", type=float, default=0.005)
    ap.add_argument("--every", type=int, default=20, help="take-over interval [steps]")
    ap.add_argument("--seg", type=int, default=20, help="label steps kept per take-over")
    ap.add_argument("--n-random", type=int, default=64)
    ap.add_argument("--cem-rounds", type=int, default=2)
    ap.add_argument("--cem-new", type=int, default=48)
    ap.add_argument("--cem-elite", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=30000)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--torch-seed", type=int, default=0)
    ap.add_argument("--no-mask", action="store_true",
                    help="ablation: no safety rule in the BC loss, the DAgger roll-outs or validation")
    args = ap.parse_args()
    global MASK
    MASK = not args.no_mask
    os.makedirs(args.out, exist_ok=True)
    fh = open(os.path.join(args.out, "log.txt"), "a")
    log(f"args {vars(args)}", fh)

    cfg = SimConfig()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = load_subset("data", read_split("data/split.json"), "train", device=dev)
    z = np.load(args.data, allow_pickle=False)
    assert list(z["tokens"]) == list(bank.tokens)
    stype = bank.stype.cpu().numpy()
    tr_ids, val_ids = split_ids(stype, args.n_val)
    json.dump({"train": [bank.tokens[i] for i in tr_ids], "val": [bank.tokens[i] for i in val_ids]},
              open(os.path.join(args.out, "split.json"), "w"), indent=0)
    expert_score = z["score"].astype(np.float64)
    log(f"scenarios: train {len(tr_ids)}, val {len(val_ids)}; expert val score {expert_score[val_ids].mean():.4f}, "
        f"expert train score {expert_score[tr_ids].mean():.4f}", fh)

    in_tr = np.isin(z["scen"], tr_ids)
    data = {"obs": z["obs"][in_tr], "act": z["act"][in_tr].astype(np.int64), "scen": z["scen"][in_tr]}
    summary = {"rounds": []}
    best_val, best_path = -1.0, None
    for rnd in range(args.rounds + 1):
        args.round = rnd
        X = torch.as_tensor(data["obs"], device=dev)
        Y = torch.as_tensor(data["act"], device=dev)
        OK = mask_of(X, cfg, dev)
        assert bool(OK.gather(1, Y[:, None]).all()), "a label is removed by the safety rule"
        if not MASK:
            OK = torch.ones_like(OK)
        log(f"round {rnd}: {len(Y)} rows ({int((Y >= 3).sum())} lane-change labels)", fh)
        model, hist, ep = train_bc(X, Y, OK, cfg, bank, val_ids, args, fh, f"r{rnd}")
        ev = evaluate(model, bank, cfg, val_ids, [SEED, 1, 2])
        by_sit = {TYPES[t]: float(ev[SEED]["score_vec"][stype[val_ids] == t].mean()) for t in range(len(TYPES))}
        log(f"round {rnd} val (policy + rule): seed 42 success {ev[SEED]['success'] * len(val_ids):.0f}/{len(val_ids)} "
            f"score {ev[SEED]['score']:.4f} by situation {({k: round(v, 3) for k, v in by_sit.items()})}; "
            f"reference seeds 1/2 score {ev[1]['score']:.4f}/{ev[2]['score']:.4f}; "
            f"(rule {'on' if MASK else 'off'}) rule interventions per episode {ev[SEED]['interventions']:.2f}", fh)
        path = os.path.join(args.out, f"round{rnd}.pt")
        model.save(path, sim_cfg=cfg, extra={"kind": "bc_dagger", "round": rnd, "epoch": ep, "seed": SEED,
                                             "data": args.data, "rows": int(len(Y)), "mask": MASK,
                                             "val_score_seed42": ev[SEED]["score"]})
        rec = {"round": rnd, "rows": int(len(Y)), "epoch": ep, "history": hist,
               "val": {str(s): {k: v for k, v in ev[s].items() if k != "score_vec"} for s in ev},
               "val_by_situation_seed42": by_sit}
        summary["rounds"].append(rec)
        if ev[SEED]["score"] > best_val + args.min_delta:
            best_val, best_path = ev[SEED]["score"], path
        elif rnd > 0:
            log(f"round {rnd} did not improve validation ({ev[SEED]['score']:.4f} <= {best_val:.4f}); stop", fh)
            break
        if rnd == args.rounds:
            break
        lab, sres = dagger_labels(model, bank, cfg, tr_ids, expert_score, args, fh)
        rec["student_train"] = {"success": int(sres["success"].sum()), "score": float(sres["score"].mean())}
        if lab is None:
            log("DAgger: nothing to relabel; stop", fh)
            break
        np.savez_compressed(os.path.join(args.out, f"dagger_round{rnd + 1}.npz"), **lab)
        for k in data:
            data[k] = np.concatenate([data[k], lab[k]])
        json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)

    import shutil
    shutil.copy(best_path, os.path.join(args.out, "best.pt"))
    shutil.copy(path, os.path.join(args.out, "last.pt"))      # the last round trained (ours: PPO init = round2 = last)
    summary["best"] = {"path": best_path, "val_score_seed42": best_val}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    log(f"best: {best_path} (val score {best_val:.4f}) -> {args.out}/best.pt", fh)


if __name__ == "__main__":
    main()
