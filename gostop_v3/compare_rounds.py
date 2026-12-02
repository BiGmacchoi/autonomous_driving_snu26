"""Compare runs/bc_dagger/round{0,1,2}.pt beyond the single seed-42 validation number.
Never touches the test split. Policy + safety rule (as in bc_dagger / gate). About 7 min on one GPU.

    python compare_rounds.py | tee runs/bc_dagger_compare.txt

A  validation 150, traffic seed 42 (the seed bc_dagger.py used to pick epochs and rounds)
B  validation 150, traffic seeds 1-9 (used for no choice) + paired bootstrap CI over scenarios
C  the 1,350 training scenarios, seeds 42/1/2 (in-sample)
D  validation 150, seeds 1-9, actions SAMPLED from the masked policy (how PPO's roll-outs start)
"""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, ".")
from gostop3.config import SimConfig
from gostop3.data import load_subset, read_split
from gostop3.ppo import ActorCritic
from gostop3.rollout import run_episodes
from gostop3.safety import allowed_actions, masked_logits, shielded_policy
from gostop3.synth import TYPES

cfg = SimConfig(); dev = "cuda"
bank = load_subset("data", read_split("data/split.json"), "train", device=dev)
sp = json.load(open("runs/bc_dagger/split.json"))
tok = {t: i for i, t in enumerate(bank.tokens)}
VAL = np.array([tok[t] for t in sp["val"]]); TR = np.array([tok[t] for t in sp["train"]])
st = bank.stype.cpu().numpy()
KEYS = ("success", "score", "collision", "danger", "violation", "missed", "timeout", "interventions", "n_lc")
SEEDS_UNSEEN = list(range(1, 10))

def sampled_policy(model, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    def fn(obs, env):
        with torch.no_grad():
            p = torch.softmax(masked_logits(model.actor(obs), allowed_actions(obs, cfg)), -1)
            return torch.multinomial(p, 1, generator=g).squeeze(-1)
    return fn

def run(fn, ids, seed):
    r = run_episodes(bank, fn, ids, cfg, seed=seed)
    return {k: np.asarray(r[k], np.float64) for k in KEYS}

out = {}
t0 = time.time()
for rnd in (0, 1, 2):
    m, _ = ActorCritic.load(f"runs/bc_dagger/round{rnd}.pt", device=dev); m.eval()
    g = shielded_policy(m, cfg)
    o = {"val42": run(g, VAL, 42),
         "val_unseen": [run(g, VAL, s) for s in SEEDS_UNSEEN],
         "train": [run(g, TR, s) for s in (42, 1, 2)],
         "val_sampled": [run(sampled_policy(m, 100 + s), VAL, s) for s in SEEDS_UNSEEN]}
    out[rnd] = o
    print(f"round {rnd} done ({time.time() - t0:.0f}s)", flush=True)

def agg(lst):   # list of dicts (seeds) -> dict of (n_scen,) per-scenario means over seeds, plus totals
    return {k: np.mean([d[k] for d in lst], 0) for k in KEYS}

def line(name, d, n_seeds, ids):
    n = len(ids)
    s = (f"  {name:28s} success {d['success'].sum() / 1:7.1f}/{n} ({d['success'].mean() * 100:5.1f}%)  score {d['score'].mean():.4f}  "
         f"coll {d['collision'].sum():5.1f}  danger {d['danger'].sum():5.1f}  missed {d['missed'].sum():5.1f}  "
         f"timeout {d['timeout'].sum():5.1f}  rule/ep {d['interventions'].mean():5.1f}  lc/ep {d['n_lc'].mean():.2f}")
    return s

print("\n=== A. validation 150, seed 42 (the seed used to pick epochs/rounds -> optimistic) ===")
for r in out: print(line(f"round {r}", out[r]["val42"], 1, VAL))
print(f"\n=== B. validation 150, unseen traffic seeds 1-9 (mean per seed; not used for any choice) ===")
for r in out: print(line(f"round {r}", agg(out[r]["val_unseen"]), 9, VAL))
print("   per situation score:")
for r in out:
    d = agg(out[r]["val_unseen"])["score"]
    print(f"     round {r}: " + "  ".join(f"{TYPES[t]} {d[st[VAL] == t].mean():.3f}" for t in range(len(TYPES))))
print("   per-seed mean score (spread):")
for r in out:
    v = [x["score"].mean() for x in out[r]["val_unseen"]]
    print(f"     round {r}: " + " ".join(f"{x:.3f}" for x in v) + f"   min {min(v):.3f} max {max(v):.3f}")
print("\n   paired difference over the 150 val scenarios (seeds 1-9 averaged per scenario), bootstrap 95% CI:")
rng = np.random.default_rng(0)
for a, b in ((1, 0), (2, 1), (2, 0)):
    for k in ("score", "success"):
        dlt = agg(out[a]["val_unseen"])[k] - agg(out[b]["val_unseen"])[k]
        bs = dlt[rng.integers(0, len(dlt), (10000, len(dlt)))].mean(1)
        print(f"     round {a} - round {b}  {k:8s} {dlt.mean():+.4f}  [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
print("\n=== C. 1,350 training scenarios (in-sample: expert + DAgger labels came from these at seed 42) ===")
for r in out:
    for s, d in zip((42, 1, 2), out[r]["train"]):
        print(line(f"round {r} seed {s}", d, 1, TR))
print("\n=== D. validation 150, SAMPLED actions under the rule (how PPO's roll-outs start), seeds 1-9 ===")
for r in out: print(line(f"round {r}", agg(out[r]["val_sampled"]), 9, VAL))
