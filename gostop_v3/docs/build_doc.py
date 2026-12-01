#!/usr/bin/env python3
"""Build the GoStop V3 design document (HTML -> PDF) in the format of the course's example
document "Closed-Loop Driving Policy Improvement" (design review, 22 Oct 2026): short, English,
four sections, every decision tagged.

Every number is read from gostop3/config.py, gostop3/synth.py and runs/eval_rules_test.json (the
control group and the reference rules on the 500 test scenarios), so the document cannot drift
from the code. The learned candidate is not measured yet.

    python lab.py evaluate && python docs/build_doc.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS, RUNS, DATA = ROOT / "docs", ROOT / "runs", ROOT / "data"

from gostop3 import SimConfig, ScenarioBank, read_split   # noqa: E402
from gostop3 import policies as P   # noqa: E402
from gostop3 import synth as S   # noqa: E402
from gostop3.obs import obs_dim   # noqa: E402
from gostop3.synth import TYPES, TYPE_LABEL_EN   # noqa: E402

TITLE = "GoStop: Reaching the Exit Lane of a Three-Lane Road"
DATE = "Design review draft, 10 November 2026"
SHORT = {"free": "Free flow", "jam": "Congestion", "accident": "Accident", "cctv": "CCTV zone", "platoon": "Platoon"}

# Choices this draft made inside the team's decisions, for the team to confirm or change.
ASSUMPTIONS = [
    ("Intent signal (congestion)", "The ego has no indicator action. A queued driver treats the ego as asking for its lane "
     "while the ego drives in the lane to its left, is not changing lanes, and its centre is between 5 m behind and "
     "20 m ahead of the driver's centre."),
    ("Yield / compete strength", "Yield: follows the ego as its leader with the normal IDM, braking at most 3 m/s². "
     "Compete: headway 0.4 s, standstill gap 1 m, acceleration up to 2.5 m/s² toward its own leader; ignores the ego "
     "until the ego has entered. Leave: tries to go left at 0.10 /s."),
    ("Zone violation", "Only a lane change *started* at or after x_cctv counts. A change started before the zone and "
     "finishing inside it does not. The episode continues after a violation; the violation blocks success and "
     "halves the score."),
    ("Zone and notice ranges", "The zone starts 0–60 m before the exit point; the notice comes 60–120 m before the "
     "zone starts (the team's example: 100 m left, 80 m usable)."),
    ("Accident stretch", "In lane 2 or lane 3 with equal probability (team: not only lane 2; add the exit lane before the "
     "exit point). Starts at 60–130 m, is 30–80 m long and always reopens by 170 m, so entering behind it before the "
     "200 m exit point is possible only at reduced speed."),
    ("Platoon", "4–7 trucks, gaps 18–30 m, 13–16 m/s; the head starts at 120–190 m and the tail often beside or "
     "behind the ego. The ego may enter a platoon gap, pass the head, or drop behind the tail."),
    ("Scenario counts", "300 training + 100 test scenarios per situation (1,500 / 500); the test count was the team's "
     "decision, the training count keeps a 3:1 ratio."),
    ("Score factors and reward", "Safety factor 0.5 for a dangerous change or a violation, exit factor 0.3 for a "
     "missed exit; reward −10 at-fault contact, −6 other contact, −5 danger, −5 violation, −2 missed, +5 exit."),
]


def load_result():
    p = RUNS / "eval_rules_test.json"
    if not p.exists():
        raise SystemExit("Run python lab.py evaluate first.")
    with open(p) as f:
        return json.load(f)


def arr(per, k):
    return np.array([np.nan if v is None else v for v in per[k]], dtype=float)


def stats(per, mask):
    m = np.asarray(mask, bool)
    mean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")
    out = {"n": int(m.sum())}
    for k in ("success", "at_fault", "collision", "danger", "violation", "reached", "missed", "timeout"):
        out[k] = int(np.nansum(arr(per, k)[m]))
    for k in ("score", "time_eff", "progress"):
        out[k] = mean(arr(per, k)[m])
    reached = arr(per, "reached")[m] > 0
    out["time_eff_reached"] = mean(arr(per, "time_eff")[m][reached])
    return out


def build():
    cfg = SimConfig()
    rd, ac, cc, jc, rc = cfg.road, cfg.action, cfg.car, cfg.judge, cfg.reward
    acc_levels = ", ".join(f"{a:+.1f}".replace("+0.0", "0") for a in ac.acc_levels)
    res = load_result()
    st = np.array(res["stype"])
    pb = res["policies"]["current_gap"]["per_scenario"]
    pg = res["policies"]["gap_seeker"]["per_scenario"]
    base, ref = stats(pb, np.ones(len(st), bool)), stats(pg, np.ones(len(st), bool))
    B = {t: stats(pb, st == t) for t in TYPES}
    G = {t: stats(pg, st == t) for t in TYPES}
    n = base["n"]
    split = read_split(DATA / "split.json")
    bank = ScenarioBank(DATA, sorted(split["test"]))
    K = bank.K
    n_train, n_test = len(split["train"]), len(split["test"])
    n_all = n_train + n_test
    n_tests = (ROOT / "gostop3" / "tests" / "test_gostop3.py").read_text().count("\ndef test_")
    per_test = n_test // len(TYPES)
    both = (arr(pb, "success") > 0) & (arr(pg, "success") > 0)

    def rng(r, nd=0):
        return f"{r[0]:.{nd}f}–{r[1]:.{nd}f}"

    per_sit = " / ".join(f"{SHORT[t]} {B[t]['success']}" for t in TYPES)
    assum_rows = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td></tr>" for a, b in ASSUMPTIONS)

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{TITLE}</title>
<style>
 @page {{ size: A4; margin: 17mm 17mm 17mm 17mm; }}
 body {{ font-family: "Liberation Sans", "Noto Sans", Arial, sans-serif; font-size: 9.6pt; line-height: 1.42; color: #1a1a1a; }}
 h1 {{ font-size: 19pt; margin: 0 0 2px 0; }}
 .sub {{ color: #555; font-size: 9pt; letter-spacing: 0.04em; margin-bottom: 12px; }}
 h2 {{ font-size: 12.5pt; margin: 14px 0 5px 0; break-after: avoid; }}
 p {{ margin: 4px 0 6px 0; }}
 table {{ border-collapse: collapse; width: 100%; margin: 5px 0 8px 0; font-size: 8.9pt; }}
 th, td {{ border: 1px solid #d5d8e0; padding: 3px 6px; vertical-align: top; text-align: left; }}
 th {{ background: #e9eef8; }}
 table.gate td:nth-child(2), table.gate td:nth-child(3) {{ white-space: nowrap; }}
 .tag {{ font-weight: bold; color: #3a4a8a; }}
 .small {{ font-size: 8.3pt; color: #555; }}
 figure {{ margin: 6px 0 8px 0; text-align: center; break-inside: avoid; }}
 figure img {{ display: block; margin: 0 auto; max-width: 100%; max-height: 205mm; }}
 figcaption {{ font-size: 8.3pt; color: #555; text-align: left; margin-top: 2px; }}
 tr {{ break-inside: avoid; }}
 .foot {{ font-size: 8pt; color: #666; margin-top: 10px; border-top: 1px solid #ccc; padding-top: 4px; }}
</style></head><body>

<h1>{TITLE}</h1>
<div class="sub">{DATE} &middot; Team GoStop: Cho Seongjong, Byeonggyeol Choi, Jeong Hochan<br>
<span class="tag">[Commitment]</span> fixed, with how it is checked &middot; <span class="tag">[Hypothesis]</span> decided by an experiment</div>

<p><b>Proposed decision.</b> On a three-lane expressway the ego starts in lane 1 (leftmost). Lane 3 is the exit lane: from
x&nbsp;=&nbsp;{rd.x_exit:.0f} m the road becomes two main lanes plus a separated right lane, so the ego must be settled in lane 3 when
it passes that point. The current planner, the <b>control group</b>, changes lanes as soon as the front and rear bumper gaps
in the next lane exceed {P.BASELINE_GAP:.0f} m and never plans its speed. On the test set it succeeds in
<b>{base['success']} of {n}</b> scenarios ({per_sit} out of {per_test} each): it collides when it enters a queue or passes a blocked lane
{rng(S.JAM_V)} m/s faster than the traffic, changes lanes inside the CCTV zone, and misses the exit behind a platoon. We train
<b>one</b> PPO policy that decides lane and acceleration together in the same closed-loop simulator and compare it with the
control under the gate below. The goal is more successful scenarios and a higher mean score with fewer dangerous lane
changes and no more collisions. The candidate's performance remains to be measured.</p>

<h2>Requirement</h2>
<p><b>Operating envelope.</b> <span class="tag">[Commitment]</span> Straight {rd.length:.0f} m road, three same-direction lanes
of {rd.lane_w:.1f} m, speed limit {rd.v_limit:.0f} m/s. The ego starts at x&nbsp;=&nbsp;0 in lane 1 at {rng(S.V0)} m/s. The exit
point is fixed at {rd.x_exit:.0f} m in every scenario; no lane change is possible beyond it. An episode runs at {1/cfg.dt:.0f} Hz for
at most {cfg.t_max:.0f} s and ends at the first contact, when the exit is reached, or when it is missed. Up to {K} other vehicles follow
the Intelligent Driver Model, notice the ego in their lane after {cc.react_time:.0f} s, and change lanes with a per-second
probability after the same safety check the judge applies to the ego. They react at once to another vehicle committing to their
lane, resolve two vehicles entering the same lane in the same step front first, never cross between lanes 2 and 3 at or past the
exit point, and start no faster than they can stop behind their leader at {S.START_DECEL:.0f} m/s&sup2;. Surrounding vehicles never
overlap: checked on all {n_all:,} scenarios with the traffic alone for {cfg.t_max:.0f} s and with every rule driving. All scenarios are generated synthetically; there are no
human logs, so the data cannot contain human near-misses, real enforcement behaviour or real driver intent.</p>



<table>
<tr><th style="width:19%">Situation</th><th>Conditions</th><th style="width:32%">Intended behaviour</th></tr>
<tr><td>1 Free flow</td>
<td>Light traffic in all lanes, gaps {rng(S.FREE_SPACING)} m, lane changes at {S.FREE_P_LC} /s per vehicle.</td>
<td>Two early lane changes, no unnecessary braking.</td></tr>
<tr><td>2 Congestion: leave / yield / compete</td>
<td>Lanes 2 and 3 queue at {rng(S.JAM_V)} m/s from {rng(S.JAM_X)} m on, gaps {rng(S.JAM_SPACING)} m; lane 1 flows. Each queued
driver is LEAVE, YIELD or COMPETE with probability 1/3: LEAVE tries to go left out of the queue ({cc.leave_p_lc} /s), YIELD opens
the gap ahead of it for an ego waiting alongside, COMPETE closes it.</td>
<td>Match the queue speed, wait beside a driver who opens a gap, never force one.</td></tr>
<tr><td>3 Accident in lane 2 or 3</td>
<td>Stopped vehicles fill lane 2 or lane 3 (1/2 each) from {rng(S.ACC_X)} m for {rng(S.ACC_LEN)} m, reopening by {S.ACC_END_MAX:.0f} m at
the latest, before the exit point. Traffic in that lane within {cc.forced_dist:.0f} m of the stretch leaves to the side.</td>
<td>Lane 2 blocked: cross before the stretch, or pass it in lane 1 and cross behind it at reduced speed. Lane 3 blocked: wait in
lane 2 and enter between the end of the stretch and the exit point. Never stop in the blocked lane.</td></tr>
<tr><td>4 CCTV / police zone</td>
<td>Medium traffic (gaps {rng(S.CCTV_SPACING)} m, {S.CCTV_P_LC} /s). From x<sub>cctv</sub> = exit point &minus; {rng(S.CCTV_BEFORE_EXIT)} m
nobody may change lanes. The ego learns of the zone only {rng(S.CCTV_NOTICE)} m before it starts; the other drivers know it.</td>
<td>Finish both lane changes before x<sub>cctv</sub>. A lane change started inside the zone is a violation.</td></tr>
<tr><td>5 Slow platoon in lane 2</td>
<td>{S.PLATOON_N[0]}&ndash;{S.PLATOON_N[1]} trucks of {S.TRUCK_L:.0f} m at {rng(S.PLATOON_V)} m/s, gaps {rng(S.PLATOON_GAP)} m, head at
{rng(S.PLATOON_HEAD)} m and tail often beside or behind the ego; trucks never change lanes. A moving blocked stretch.</td>
<td>Match speed and enter a platoon gap, pass the head, or drop behind the tail, then cross before the exit point.</td></tr>
</table>

<figure><img src="fig_situations_en.png">
<figcaption>The five situations at t&nbsp;=&nbsp;0 (test set). Blue: ego. Grey: cars, dark grey: trucks, red: stopped vehicles. In B,
orange / green / purple are LEAVE / YIELD / COMPETE drivers. The tinted lane is the exit lane; the dotted line is the exit point,
after which a separator closes it off. In D the hatched band is the CCTV zone and the dashed line the notice point.</figcaption></figure>

<p><b>Scope boundary.</b> Scenario ranges describe the generator, not coverage of every combination. Curved roads, on-ramps,
signals, emergency vehicles, perception errors, more than {K} vehicles, driver types outside congestion and any reaction of
other drivers to the ego beyond the IDM response and the three types are outside this version. Results hold for this
simulator only.</p>

<p><b>Control interface.</b> <span class="tag">[Commitment]</span> Input: {obs_dim(cfg)} values at every step: the ego (7),
distance to the exit point (1), whether a lane-change deadline before the exit point is known and the distance to the known
deadline (2), and for the left, current and right lane each: lane exists, nearest vehicle ahead present / bumper gap / closing
speed, nearest vehicle behind present / gap / closing speed (3&nbsp;&times;&nbsp;7), and time (1). Output every {cfg.dt:.1f} s:
one of {cfg.n_actions} actions, lane {{keep, right, left}} &times; acceleration {{{acc_levels}}} m/s&sup2;; speed is clipped to
{ac.v_min:.0f}&ndash;{rd.v_limit:.0f} m/s; a lane change takes {ac.lc_duration:.0f} s and cannot be aborted. Not available to the
policy: future positions of other vehicles, their random lane-change draws, their driver types, the situation label, and the
CCTV zone before the notice point.</p>

<p><b>Required improvement.</b> More successful scenarios and a higher mean score; fewer dangerous lane changes. Do not
increase contacts, zone violations or missed exits. Dynamics, judge, action set and termination stay fixed.</p>

<h2>Verification gate</h2>
<p>Compare control and candidate on the same fixed {n} test scenarios ({per_test} per situation) with identical initial states,
driver model and random draws (fixed per scenario, step and vehicle, so a replay reproduces the run), deterministic argmax
actions, no resets. Every episode counts, including failures.</p>
<table>
<tr><th style="width:22%">Metric</th><th>Definition (per scenario)</th></tr>
<tr><td>Dangerous lane change</td><td>From the start of a lane change to {jc.lc_window:.0f} s after it: a target-lane bumper gap below
{jc.danger_gap:.0f} m, or a target-lane follower needing more than {jc.danger_decel:.0f} m/s&sup2; to keep a {jc.decel_margin:.0f} m
margin after a {jc.react_time:.0f} s reaction (closing&sup2; / 2(gap &minus; {jc.decel_margin:.0f} &minus; closing &times;
{jc.react_time:.0f})). Vehicles moving into the target lane count.</td></tr>
<tr><td>At-fault / total contact</td><td>At-fault: contact during a lane change or within {jc.fault_window:.0f} s after it, or with a
vehicle whose centre is not behind the ego. Total: any contact.</td></tr>
<tr><td>Zone violation</td><td>A lane change started at or after x<sub>cctv</sub>.</td></tr>
<tr><td>Exit reached / missed</td><td>Reached: the rear bumper passes the exit point while the ego is in lane 3, not changing lanes,
{jc.lc_window:.0f} s after its last change. Missed: the front bumper passes the exit point in another lane or mid change.
Timeout at {cfg.t_max:.0f} s.</td></tr>
<tr><td>Success</td><td>No contact, no dangerous lane change, no zone violation, exit reached.</td></tr>
<tr><td>Score</td><td>safety &times; exit &times; time: safety = 0 after any contact, {jc.risk_factor} after a dangerous change or a
violation, else 1; exit = 1 if reached, else {jc.missed_factor}; time = clip(1 &minus; (t<sub>exit</sub> &minus; t<sub>ref</sub>) /
{jc.time_allow:.0f} s, 0, 1) if reached, else 1, with t<sub>ref</sub> = {rd.x_exit:.0f} m / min(v<sub>0</sub>, mean initial speed in lane 3).</td></tr>
</table>
<table class="gate">
<tr><th>Acceptance measure</th><th>Control ({n} test)</th><th>Candidate must</th></tr>
<tr><td>Successful scenarios</td><td>{base['success']} / {n}</td><td>Increase (strict)</td></tr>
<tr><td>Mean score</td><td>{base['score']:.4f}</td><td>Increase (strict)</td></tr>
<tr><td>Dangerous lane-change scenarios</td><td>{base['danger']} / {n}</td><td>Decrease</td></tr>
<tr><td>At-fault contact scenarios</td><td>{base['at_fault']} / {n}</td><td>Match or improve</td></tr>
<tr><td>Total contact scenarios</td><td>{base['collision']} / {n}</td><td>Match or improve</td></tr>
<tr><td>Zone-violation scenarios</td><td>{base['violation']} / {n}</td><td>Match or improve</td></tr>
<tr><td>Missed exit + timeout scenarios</td><td>{base['missed'] + base['timeout']} / {n}</td><td>Match or improve</td></tr>
<tr><td>Success per situation (1&ndash;5)</td><td>{' / '.join(str(B[t]['success']) for t in TYPES)} of {per_test}</td><td>No situation below the control</td></tr>
<tr><td>Mean time efficiency where both succeed</td><td>{float(np.nanmean(arr(pb, 'time_eff')[both])):.3f} ({int(both.sum())} scen.)</td><td>&ge; control &minus; 0.05</td></tr>
</table>
<p><b>Acceptance rule.</b> <span class="tag">[Commitment]</span> All nine rows must hold; a failed row sends the work back to the
design, not forward. The control is rerun with the same evaluator before the candidate is judged, and the rerun must match the
numbers above. Counts are compared, not rates: with {per_test} episodes per situation a zero count still leaves a 95% upper bound
near 3%. Every scenario the control passes and the candidate fails is reviewed with its video, and aggregate gains are reported
next to the per-situation table.</p>

<h2>Instruction</h2>
<p><b>Build the candidate.</b> One policy for all five situations; no situation classifier and no per-situation policy, because
the label is not observed and situations overlap. Actor and critic: 2-layer, 128-unit tanh MLPs. PPO on the {n_train:,} training
scenarios, seed 0; each training episode redraws the other drivers' random decisions, evaluation uses the fixed draws. Reward
per step: {rc.progress:.0f} &times; progress toward the exit point, {rc.exit_bonus:+.0f} exit reached, {rc.missed:+.0f} missed,
{rc.at_fault:+.0f} at-fault contact, {rc.collision:+.0f} other contact, {rc.danger:+.0f} dangerous lane change, {rc.violation:+.0f} zone
violation, {rc.lane_change:+.1f} per lane change started. <span class="tag">[Hypothesis]</span> Budget,
initialisation (from scratch or behaviour cloning from the hand-written reference rule) and reward weights are set in the training
stage and recorded here with the steps actually completed; the team has deferred this decision. A hand-written reference rule
(projected gap plus speed positioning) reaches {ref['success']} / {n} on this set ({' / '.join(str(G[t]['success']) for t in TYPES)}
per situation) without knowing the zone or the driver types; it stays a reference and possible teacher, not the control.</p>

<p><b>Verify in stages.</b> (1) Simulator tests written from the situation definitions, with expected outcomes set by the team
({n_tests} tests pass: the lane-keeping policy misses every exit, stopped vehicles never move, lane 2 reopens behind the stretch, a lane
change takes {ac.lc_duration:.0f} s, a YIELD driver opens and a COMPETE driver closes the gap beside a waiting ego, LEAVE drivers
only go left, the zone is hidden until the notice, nobody changes lanes inside it, a change started inside it is flagged, the score
factors hold, no two surrounding vehicles ever overlap, none crosses the separator). (2) The control measured on the {n} test scenarios: the numbers above, entered before training (done). (3)
Representative cases of all five situations and the control's failures, with videos. (4) The complete gate. Learning curves and
the train/test success gap are diagnostics, not acceptance measures. Scenario lists, the control rule and the evaluator are frozen now.</p>

<p><b>Review the evidence.</b> Submit the code and configuration, scenario lists, the control-group results, the training record,
overall and per-situation tables, and videos of improved and regressed cases. Every divergence from this document is classified as
assumption broken, spec defect, implementation defect, declared criterion change, or kept, with the tests whose expected values changed.</p>

<p><b>Decision boundary.</b> If the gate and the failure review pass, the candidate becomes the simulation baseline for the final
presentation; otherwise the control is kept and the design revised. The test scenarios are not used in training but come from the
same generator, so acceptance establishes improvement on this simulator only.</p>

<h2>Choices made in this draft (for the team to confirm)</h2>
<p>The team fixed the five situations, the driver types and their 1/3 mix, the prohibition zone, the finite accident stretch, the
moving platoon, three lanes with the exit point at {rd.x_exit:.0f} m, the control rule, {per_test} test scenarios per situation and the
multiplicative score. The values below were needed to run the simulator and were chosen by the implementer; each is one line in
<code>gostop3/config.py</code> or <code>gostop3/synth.py</code>.</p>
<table>
<tr><th style="width:22%">Item</th><th>Choice</th></tr>
{assum_rows}
</table>
<div class="foot">Numbers in this document are read from the code (gostop3/config.py, gostop3/synth.py) and from
runs/eval_rules_test.json.</div>
</body></html>"""
    DOCS.mkdir(parents=True, exist_ok=True)
    out_html = DOCS / "GoStop_V3_Design_Doc.html"
    out_html.write_text(html, encoding="utf-8")
    out_pdf = DOCS / "GoStop_V3_Design_Doc.pdf"
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome:
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                        f"--print-to-pdf={out_pdf}", str(out_html)], check=True, capture_output=True, timeout=120)
        print("PDF:", out_pdf)
    else:
        print("No Chrome found; HTML only:", out_html)
    return out_pdf


if __name__ == "__main__":
    build()
