"""Print the report's quantitative tables from the regenerated result files and compare them, scenario by
scenario, with the committed copies that reproduce.sh saved before re-running anything.

    python check_repro.py --snapshot <dir with the committed files>

Table 2 (gate), Table 3 (baselines and ablations), Figure 3 (success by situation, A/B/C/D/E columns), the paired
bootstrap intervals of §2.2 and §3.2, and Table 4 (failure classes). Exit code 1 if anything differs.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent / "runs"
TYPES = ["free", "jam", "accident", "cctv", "platoon"]
OUTCOME_KEYS = ("success", "at_fault", "collision", "danger", "violation", "reached", "missed", "timeout")
# paired bootstrap over the 500 matched scenarios: 10,000 resamples; seed 57 gives the intervals in the report
BOOT_N, BOOT_SEED = 10000, 57
COMPARED_JSON = ("comparison.json", "comparison_baselines.json", "nomask_test.json", "causes_ppo_bc_dagger_r2.json")
COMPARED_CSV = ("failures_ppo_bc_dagger_r2.csv", "failures_grpo_bc_dagger.csv")


def load(name, root=RUNS):
    return json.loads((root / name).read_text(encoding="utf-8"))


def arr(pol, key):
    return np.array([np.nan if v is None else v for v in pol["per_scenario"][key]], float)


def count(pol, key):
    return int(np.nansum(arr(pol, key)))


def paired_ci(a, b):
    d = arr(a, "score") - arr(b, "score")
    rng = np.random.default_rng(BOOT_SEED)
    bs = d[rng.integers(0, len(d), size=(BOOT_N, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def by_type(result, pol):
    st = np.array(result["stype"])
    s = arr(pol, "success")
    return "/".join(str(int(s[st == t].sum())) for t in TYPES)


def gate_table(g):
    base, ours = g["policies"]["current_gap"], g["policies"]["ppo_bc_dagger_r2"]
    shared = (arr(base, "success") > 0.5) & (arr(ours, "success") > 0.5)
    te = lambda p: float(arr(p, "time_eff")[shared].mean())
    mt = lambda p: f"{count(p, 'missed')} + {count(p, 'timeout')} = {count(p, 'missed') + count(p, 'timeout')}"
    rows = [("Clean successes / 500", count(base, "success"), count(ours, "success")),
            ("Mean score", f"{arr(base, 'score').mean():.4f}", f"{arr(ours, 'score').mean():.4f}"),
            ("Dangerous-change scenarios", count(base, "danger"), count(ours, "danger")),
            ("At-fault / total contacts", f"{count(base, 'at_fault')} / {count(base, 'collision')}",
             f"{count(ours, 'at_fault')} / {count(ours, 'collision')}"),
            ("CCTV violations", count(base, "violation"), count(ours, "violation")),
            ("Missed exit + timeout", mt(base), mt(ours)),
            ("Success by A/B/C/D/E", by_type(g, base), by_type(g, ours)),
            (f"Time efficiency, shared {int(shared.sum())} successes", f"{te(base):.4f}", f"{te(ours):.4f}")]
    print("\nTable 2 · acceptance gate (runs/comparison.json)")
    print(f"  {'measure':40s} {'current-gap':>16s} {'final policy':>16s}")
    for name, b, o in rows:
        print(f"  {name:40s} {str(b):>16s} {str(o):>16s}")
    m, lo, hi = paired_ci(ours, base)
    only_ours = int(((arr(ours, "success") > 0.5) & (arr(base, "success") < 0.5)).sum())
    only_base = int(((arr(base, "success") > 0.5) & (arr(ours, "success") < 0.5)).sum())
    print(f"  score difference {m:+.4f}, paired bootstrap 95% [{lo:.3f}, {hi:.3f}]; "
          f"only final succeeds {only_ours}, only baseline succeeds {only_base}")


def baseline_tables(b, n):
    P, N = b["policies"], n["policies"]
    rows = [("Current-gap baseline", P["current_gap"]), ("Gap seeker · rule reference", P["gap_seeker"]),
            ("BC + DAgger only", P["round2"]), ("PPO from scratch + rule", P["ppo_scratch_h256"]),
            ("GRPO after BC + DAgger + rule", P["grpo_bc_dagger"]),
            ("Final: BC + DAgger -> PPO + rule", P["ppo_bc_dagger_r2"]),
            ("BC + DAgger -> PPO, no rule in training/evaluation", N["ppo_bc_dagger_nomask_norule"]),
            ("Final model with rule removed only at evaluation", P["ppo_bc_dagger_r2_norule"])]
    print("\nTable 3 · baselines and ablations (runs/comparison_baselines.json, runs/nomask_test.json)")
    print(f"  {'policy':52s} {'success':>7s} {'score':>6s} {'contact':>7s} {'danger':>6s} {'CCTV':>5s}  A/B/C/D/E")
    for name, p in rows:
        res = b if any(p is v for v in P.values()) else n
        print(f"  {name:52s} {count(p, 'success'):7d} {arr(p, 'score').mean():6.3f} {count(p, 'collision'):7d} "
              f"{count(p, 'danger'):6d} {count(p, 'violation'):5d}  {by_type(res, p)}")
    print("\nPaired score difference, final minus each policy (bootstrap 95%, §2.2 and §3.2)")
    ours = P["ppo_bc_dagger_r2"]
    for name, p in rows:
        if p is ours:
            continue
        m, lo, hi = paired_ci(ours, p)
        print(f"  {name:52s} {m:+.4f} [{lo:+.3f}, {hi:+.3f}]")


def failure_table():
    rows = list(csv.DictReader(open(RUNS / "failures_ppo_bc_dagger_r2.csv", encoding="utf-8-sig")))
    print(f"\nTable 4 · failure classes of the final policy (runs/failures_ppo_bc_dagger_r2.csv, {len(rows)} failures)")
    for (sit, cause), k in sorted(Counter((r["situation"], r["cause"]) for r in rows).items()):
        print(f"  {sit:8s} {cause:40s} {k}")


def compare(snapshot):
    """Committed copy vs regenerated file. Per-scenario outcomes must match exactly, scores within 1e-4."""
    bad = []
    for name in COMPARED_JSON:
        old, new = load(name, snapshot), load(name)
        if "policies" not in old:                              # causes_*.json: the whole analysis
            same = old == new
            print(f"  {name:36s} {'identical' if same else 'DIFFERS'}")
            bad += [] if same else [name]
            continue
        for pol in old["policies"]:
            if pol not in new["policies"]:
                print(f"  {name:36s} {pol:28s} MISSING"); bad.append(f"{name}:{pol}"); continue
            o, w = old["policies"][pol]["per_scenario"], new["policies"][pol]["per_scenario"]
            diff = [i for i in range(len(o["score"]))
                    if any(o[k][i] != w[k][i] for k in OUTCOME_KEYS) or abs(o["score"][i] - w["score"][i]) > 1e-4]
            print(f"  {name:36s} {pol:28s} {'identical' if not diff else f'{len(diff)} scenarios differ'}")
            bad += [f"{name}:{pol}"] if diff else []
    for name in COMPARED_CSV:
        key = lambda f: [(r["token"], r["cause"]) for r in csv.DictReader(open(f, encoding="utf-8-sig"))]
        same = key(snapshot / name) == key(RUNS / name)
        print(f"  {name:36s} {'identical' if same else 'DIFFERS'}")
        bad += [] if same else [name]
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, help="directory with the committed result files")
    args = ap.parse_args()
    gate_table(load("comparison.json"))
    baseline_tables(load("comparison_baselines.json"), load("nomask_test.json"))
    failure_table()
    if args.snapshot:
        print(f"\nRegenerated vs committed ({args.snapshot})")
        bad = compare(args.snapshot)
        print("\nREPRODUCED: every regenerated table matches the committed results." if not bad
              else f"\nDIFFERENCES in {len(bad)} item(s): {', '.join(bad)}")
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
