"""Re-evaluate the released policies on the 500 test scenarios (traffic seed 0, greedy actions) and rewrite
the result files behind report Table 3 and Figure 3. Nothing is trained.

    python reproduce_tables.py

runs/comparison_baselines.{json,csv}, runs/comparison_baselines_by_type.csv (+ _ko.csv)
    current_gap, gap_seeker, BC + DAgger round 2, PPO from scratch, GRPO, final PPO (with and without the rule)
runs/nomask_test.{json,csv}, runs/nomask_test_by_type.csv (+ _ko.csv)
    the ablation trained without the rule (final DAgger round and PPO), each with and without the rule

Table 2 (the gate) comes from `python lab.py compare --model runs/ppo_bc_dagger_r2.pt` (runs/comparison.json).
"""
from lab import RUNS, evaluate, load_policies

BASELINES = ["current_gap", "gap_seeker", "runs/bc_dagger/round2.pt", "runs/ppo_scratch_h256.pt",
             "runs/grpo_bc_dagger.pt", "runs/ppo_bc_dagger_r2.pt"]
# the policies kept in runs/comparison_baselines.json (load_policies adds a "_norule" twin for every model)
BASELINE_KEYS = ["current_gap", "gap_seeker", "round2", "ppo_scratch_h256", "grpo_bc_dagger",
                 "ppo_bc_dagger_r2", "ppo_bc_dagger_r2_norule"]
NOMASK = ["runs/ppo_bc_dagger_nomask.pt", "runs/bc_dagger_nomask/last.pt"]


def main():
    pols = load_policies(BASELINES)
    evaluate({k: pols[k] for k in BASELINE_KEYS}, subset="test", out=RUNS / "comparison_baselines.json")
    evaluate(load_policies(NOMASK), subset="test", out=RUNS / "nomask_test.json")


if __name__ == "__main__":
    main()
