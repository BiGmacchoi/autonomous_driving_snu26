#!/usr/bin/env bash
# Reproduce every quantitative table and GIF in report/GoStop_V3_Final_Report.pdf from the released weights.
# Nothing is trained: all policies are loaded from gostop_v3/runs/*.pt. From a clean checkout:
#
#     pip install -r requirements-lock.txt
#     bash reproduce.sh                  # or: PY=/path/to/python bash reproduce.sh
#
# The committed result files are copied aside first; the last step prints the report's tables from the
# regenerated files and compares them, scenario by scenario, with the committed ones (exit code 1 if they differ).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python}"
cd "$ROOT/gostop_v3"

SNAP="$(mktemp -d)"
trap 'rm -rf "$SNAP"' EXIT
cp runs/comparison.json runs/comparison_baselines.json runs/nomask_test.json runs/causes_ppo_bc_dagger_r2.json \
   runs/failures_ppo_bc_dagger_r2.csv runs/failures_grpo_bc_dagger.csv "$SNAP"/

step() { printf '\n== [%s] %s\n' "$1" "$2"; }

step 1/8 "simulator and safety-rule tests"
"$PY" -m pytest -q gostop3/tests

step 2/8 "acceptance gate, Table 2: current-gap baseline vs final policy on the 500 test scenarios"
"$PY" lab.py compare --model runs/ppo_bc_dagger_r2.pt

step 3/8 "baselines and ablations, Table 3 and Figure 3"
"$PY" reproduce_tables.py

step 4/8 "failure classes, Table 4 (final policy) and section 3.2 (GRPO)"
"$PY" analyze_failures.py --model runs/ppo_bc_dagger_r2.pt
"$PY" analyze_failures.py --model runs/grpo_bc_dagger.pt

step 5/8 "failure causes, sections 4.2-4.4"
"$PY" analyze_causes.py --model runs/ppo_bc_dagger_r2.pt

step 6/8 "GIFs of improved, rule-recovered and regressed cases (gostop_v3/runs/gate_gifs/)"
"$PY" make_gate_gifs.py

step 7/8 "report figures 3-6 (report/assets/)"
"$PY" ../report/make_figures.py
"$PY" ../report/make_case_figures.py

step 8/8 "report tables from the regenerated files, compared with the committed ones"
"$PY" check_repro.py --snapshot "$SNAP"
