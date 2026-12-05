# Case selection and matched regression replay notes

## Figure 5: selection of two statistically central examples

The 28 final-PPO test failures have four aggregated primary types: 11 exit changes that settle too late, 10 rule-permitted dangerous changes, 4 late/blocked requests (including one timeout), and 3 contacts. The two largest types cover 21/28 failures (75%). Figure 5 takes one case from each of these two types. Within each type, the selected case minimizes the sum of absolute deviations from the type's medians, divided by the median absolute deviation (MAD) for each diagnostic variable. This is a within-sample, within-type selection rule, not a claim that two episodes represent every failure mechanism or a wider traffic population.

| Primary type | Diagnostic variables and type medians | Selected case and its values |
|---|---|---|
| Exit change settles too late (11) | First blocked time 3.0 s; PPO speed change over next 5 s −2.0 m/s; future-aware planner speed change −6.5 m/s | A #00197: 3.0 s, −2.3 m/s, −6.5 m/s |
| Rule-permitted dangerous change (10) | Ego speed change through worst gap −2.4 m/s; constant-speed predicted gap 6.05 m; actual minimum gap 2.4 m | B #01477: −3.9 m/s, 6.0 m, 2.4 m |

The values are from `gostop_v3/runs/causes_ppo_bc_dagger_r2.json`; the class counts are from `gostop_v3/runs/failures_ppo_bc_dagger_r2.csv`. B #01477 shows ego braking and a shrinking rear gap, the dominant dangerous-change subtype. For the 23 matched IDs where neither policy succeeds, final PPO's primary types are 10 dangerous changes, 8 late-settling exit changes, 3 late/blocked requests (including one timeout), and 2 contacts. Thus Figure 6's contact and late-settlement cases are two illustrations among four types.

## Five baseline-only successes

The five scenario IDs below are the complete set on which the current-gap baseline succeeds and final PPO fails in the 500-case test evaluation. The replay uses the saved `gostop_v3/runs/ppo_bc_dagger_r2.pt` model, the test split, surrounding-traffic seed 0, the model checkpoint's simulator configuration, and greedy masked PPO actions. Baseline actions use `RULES[CONTROL_GROUP]`. This matches the gate evaluation and the animations indexed by `gostop_v3/runs/gate_gifs/index.md`.

| ID | Baseline second right-change start | PPO second right-change start | PPO outcome | PPO blocked right requests |
|---|---:|---:|---|---:|
| 00197 | 3.0 s | 7.8 s | Missed exit at 10.7 s, before change settled | 48 |
| 00510 | 3.0 s | Never | Missed exit at 10.4 s | 74 |
| 01048 | 3.0 s | 8.0 s | Missed exit at 10.0 s, before change settled | 50 |
| 01944 | 4.0 s | 8.8 s | Missed exit at 11.6 s, before change settled | 58 |
| 01394 | 5.3 s | 7.0 s | Contact during the second change at 8.2 s | 40 |

For the four missed exits, `gostop_v3/runs/causes_ppo_bc_dagger_r2.md` reports that a future-aware planner could recover from the first blocked state in all four. Over the next five seconds, PPO/planner speed changes were −2.3/−6.5 m/s (#00197), −6.2/−10.9 (#00510), −0.1/−8.7 (#01048), and −0.2/−5.1 (#01944). These are case-specific evidence for inadequate slowing or waiting after a blocked request; the planner uses future information, so this is evidence of recoverability, not proof that the PPO observation alone always suffices.

## #01394 contact mechanism

The baseline begins right changes at 2.3 and 5.3 s and reaches the exit cleanly at 15.5 s; its minimum speed is 5.8 m/s. PPO begins at 4.0 and 7.0 s. Its first change approaches a 12.0 m truck in lane 1; the danger flag is raised at 6.8 s, before the second change. At 7.2 s, the truck is still in the source lane and only 2.3 m ahead by bumper gap. PPO is moving at 13.1 m/s versus the truck's 11.6 m/s. PPO then selects acceleration; its speed reaches 14.6 m/s and it contacts that truck at 8.2 s.

The simulator commits `env.lane` to lane 2 as soon as the second change starts (`gostop3/env.py`), although the ego body still overlaps lane 1. The safety rule's longitudinal check uses the observation's current-lane block (`gostop3/safety.py`, `gostop3/obs.py`). At 7.2 s this block reports a 31.1 m front gap in lane 2, while the source-lane truck's bumper gap is 2.3 m; the rule allows acceleration. The truck remains represented in the adjacent-lane observation, so this is a check/decision limitation, not a missing vehicle from the observation.

As a diagnostic counterfactual, overriding PPO with speed hold or braking from 7.1 to 8.2 s removes the contact in the same replay, but the prior danger flag remains and the run is not a clean success. This supports acceleration as the immediate contact trigger, while an earlier gap or speed decision is needed for a clean outcome. The counterfactual is an isolated replay, not a trained-policy result.
