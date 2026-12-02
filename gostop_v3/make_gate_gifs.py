#!/usr/bin/env python3
"""GIFs after the gate: the same test scenario driven by several policies, one row each, with the gate's
draws (seed 0), so every drive here is exactly the drive the gate counted (checked against
runs/comparison.json).

    1_improved/       control fails, ours (PPO + safety rule) succeeds
                      - the five scenarios the deck's control-failure slide showed (one per situation), and
                      - per situation, a contact / dangerous lane change / CCTV-zone lane change of the control
                        (the first of these that occurs, in that order) when the deck scenario of that
                        situation does not already show it; the drive closest to the median control length.
    2_rule_recovery/  the same PPO network without the safety rule makes contact, with the rule it succeeds;
                      one per situation, the drive closest to the median no-rule length.
    3_regressed/      control succeeds, ours fails: every such scenario (the gate's failure review).

Real time by default (3 simulation steps = 0.3 s per frame, like the deck GIFs); the last frame stays 2.5 s.
Also writes the last frame as PNG and an index (index.json, index.md).

    python make_gate_gifs.py                       # model runs/ppo_bc_dagger_r2.pt -> runs/gate_gifs/
    python make_gate_gifs.py --speed 2             # twice real time
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from gostop3 import SimConfig, ScenarioBank, read_split   # noqa: E402
from gostop3.env import EPISODE_KEYS, VecEnv   # noqa: E402
from gostop3.policies import RULES, CONTROL_GROUP   # noqa: E402
from gostop3.ppo import ActorCritic   # noqa: E402
from gostop3.rollout import CAR_COLS, EGO_COLS, _state, torch_policy   # noqa: E402
from gostop3.safety import shielded_policy   # noqa: E402
from gostop3 import viz as V   # noqa: E402

TYPES = ("free", "jam", "accident", "cctv", "platoon")
FAIL_ORDER = ("collision", "danger", "violation", "timeout", "missed")
STAMP = {"collision": "CONTACT", "danger": "DANGEROUS LANE CHANGE", "violation": "LANE CHANGE IN CCTV ZONE",
         "timeout": "TIMEOUT", "missed": "MISSED EXIT", "success": "SUCCESS"}
RED, GREEN = "#b3261e", "#2e7d32"
ROWS = {"control": ("Control: current-gap rule", "#cf6f36"),
        "ours": ("Ours: PPO + safety rule", V.EGO_COLOUR),
        "norule": ("Same PPO, safety rule off", "#7f8c8d")}
# the deck's control-failure slide (design repo docs/deck/gifs.json): one test drive per situation
DECK = {"free": "gostop3_s15500512_00153", "jam": "gostop3_s15500512_00890",
        "accident": "gostop3_s15500512_00846", "cctv": "gostop3_s15500512_00111",
        "platoon": "gostop3_s15500512_01910"}
BEHIND, AHEAD = 35.0, 65.0          # camera window around each row's ego [m]
EVERY = 3                           # simulation steps per frame
HOLD_MS = 2500
ROW_IN, LABEL_IN, HEAD_IN, W_IN, DPI = 2.0, 0.36, 0.36, 8.9, 100


def outcome(d):
    if d["success"] > 0:
        return "success"
    return next((k for k in FAIL_ORDER if d[k] > 0), "missed")


def drive(bank, cfg, fn, sc, seed=0):
    """One episode on scenario ``sc``: states per step, sticky (danger, violation) flags per step, result."""
    ids = np.array([sc])
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=ids, auto_reset=False, seed=seed)
    obs = env.reset(ids)
    states, flags, ep = [_state(env)[0]], [(False, False)], None
    for _ in range(cfg.steps + 1):
        if not bool(env.alive.any()):
            break
        with torch.no_grad():
            u = fn(obs, env)
        obs, _, _, info = env.step(u)
        states.append(_state(env)[0])
        flags.append((bool(env.flag["danger"][0]), bool(env.flag["violation"][0])))
        if "episode" in info:
            ep = {k: float(info["episode"][k][0]) for k in EPISODE_KEYS}
    assert ep is not None, sc
    return np.array(states), flags, ep


def draw_row(ax, lab, cfg, bank, sc, tr, fl, f, label, colour, out):
    n = int(bank.n_lanes[sc]); x_exit = float(bank.x_exit[sc]); w = cfg.road.lane_w
    end = len(tr) - 1
    g = min(f, end)
    ex, ey, eyaw, ev = tr[g, :EGO_COLS]
    V.draw_road(ax, cfg, n, ex - BEHIND, ex + AHEAD, x_exit, lang="en", exit_label=False)
    top, bot = V.lane_y(cfg, n, 0) + w / 2, V.lane_y(cfg, n, n - 1) - w / 2
    if not np.isnan(float(bank.x_cctv[sc])):
        V.draw_zone(ax, cfg, n, float(bank.x_cctv[sc]), float(bank.x_notice[sc]), x_exit, lang="en", fs=1.55)
    ax.annotate(f"exit point {x_exit:.0f} m", (x_exit, bot - 0.3), ha="right", va="top", fontsize=14,
                color="#7a5a1e", xytext=(-4, 0), textcoords="offset points")
    cars = tr[g, EGO_COLS:].reshape(bank.K, CAR_COLS)
    for k in range(bank.K):
        if cars[k, 4] > 0.5:
            V._box(ax, cars[k, 0], cars[k, 1], cars[k, 2], float(bank.c_length[sc, k]), float(bank.c_width[sc, k]),
                   V.vehicle_colour(bank, sc, k))
    V._box(ax, ex, ey, eyaw, cfg.veh.ego_l, cfg.veh.ego_w, V.EGO_COLOUR, z=8)
    ax.annotate("ego", (ex, ey + 0.5 * w), ha="center", va="bottom", fontsize=14, color=V.EGO_COLOUR,
                fontweight="bold", zorder=9)
    ax.set_aspect("auto")
    ax.set_xlim(ex - BEHIND, ex + AHEAD)
    ax.set_ylim(bot - 1.7 * w, top + 1.1 * w)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    # the strip above the road: who drives, time and speed, and the outcome stamp
    lab.set_axis_off()
    lab.text(0.008, 0.5, label, transform=lab.transAxes, ha="left", va="center", fontsize=13, fontweight="bold",
             color=colour)
    lab.text(0.30, 0.5, f"t = {g * cfg.dt:4.1f} s   {ev:4.1f} m/s", transform=lab.transAxes, ha="left",
             va="center", fontsize=12, color=V.INK2, family="DejaVu Sans Mono")
    stamp = None
    if f >= end:
        stamp = out
    elif fl[g][0]:
        stamp = "danger"
    elif fl[g][1]:
        stamp = "violation"
    if stamp:
        lab.text(0.992, 0.5, STAMP[stamp], transform=lab.transAxes, ha="right", va="center", fontsize=15,
                 fontweight="bold", color="white", zorder=20,
                 bbox=dict(boxstyle="round,pad=0.25", fc=GREEN if stamp == "success" else RED, ec="none"))


def render(cfg, bank, sc, rows, header, path, speed):
    import matplotlib.pyplot as plt
    from PIL import Image
    R = LABEL_IN + ROW_IN
    H = HEAD_IN + R * len(rows)
    stop = max(len(r["tr"]) - 1 for r in rows)
    steps = list(range(0, stop, EVERY)) + [stop]
    frames = []
    for f in steps:
        fig = plt.figure(figsize=(W_IN, H), dpi=DPI)
        fig.text(0.008, 1 - 0.5 * HEAD_IN / H, header, ha="left", va="center", fontsize=13, color=V.INK)
        for j, r in enumerate(rows):
            y0 = 1 - (HEAD_IN + R * j) / H                  # top of this row
            lab = fig.add_axes([0, y0 - LABEL_IN / H, 1, LABEL_IN / H])
            ax = fig.add_axes([0, y0 - R / H, 1, ROW_IN / H])
            draw_row(ax, lab, cfg, bank, sc, r["tr"], r["fl"], f, r["label"], r["colour"], r["out"])
            if j:
                fig.add_artist(plt.Line2D([0, 1], [y0] * 2, color="#9a9890", lw=1.2))
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    durs = [int(round(EVERY * cfg.dt * 1000 / speed))] * (len(frames) - 1) + [HOLD_MS]
    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=128) for im in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    frames[-1].save(path.with_suffix(".png"))
    return frames[0].size


def nearest_median(cands, length):
    lens = np.array([length[i] for i in cands])
    return int(cands[int(np.argmin(np.abs(lens - np.median(lens))))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs/ppo_bc_dagger_r2.pt")
    ap.add_argument("--comparison", default="runs/comparison.json")
    ap.add_argument("--out", default="runs/gate_gifs")
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()
    V.setup_korean_font()
    cfg = SimConfig()
    split = read_split(ROOT / "data" / "split.json")
    bank = ScenarioBank(ROOT / "data", sorted(split["test"]))
    model, ck = ActorCritic.load(ROOT / args.model, device="cpu")
    model.eval()
    cfg_m = SimConfig.from_dict(ck["sim_cfg"])
    stem = Path(args.model).stem
    pols = {"control": (RULES[CONTROL_GROUP], cfg, CONTROL_GROUP),
            "ours": (shielded_policy(model, cfg_m), cfg_m, stem),
            "norule": (torch_policy(model), cfg_m, stem + "_norule")}

    comp = json.loads((ROOT / args.comparison).read_text())
    assert comp["tokens"] == bank.tokens, "comparison.json is not on this test set"
    per = {k: comp["policies"][name]["per_scenario"] for k, (_, _, name) in pols.items()}
    stype = list(comp["stype"])
    oc = {k: [outcome({m: (per[k][m][i] or 0) for m in ("success",) + FAIL_ORDER}) for i in range(bank.S)]
          for k in pols}
    length = {k: [per[k]["length"][i] for i in range(bank.S)] for k in pols}

    jobs = []   # (category, situation, scenario index, row keys, note)
    for t in TYPES:
        i = bank.tokens.index(DECK[t])
        if oc["control"][i] != "success" and oc["ours"][i] == "success":
            jobs.append(("1_improved", t, i, ("control", "ours"), "deck slide"))
        shown = oc["control"][i]
        idx = [j for j in range(bank.S) if stype[j] == t and oc["ours"][j] == "success"]
        for kind in ("collision", "danger", "violation"):
            cands = [j for j in idx if oc["control"][j] == kind]
            if cands:
                if kind != shown:
                    jobs.append(("1_improved", t, nearest_median(cands, length["control"]), ("control", "ours"),
                                 f"control {kind}"))
                break
    used = {j[2] for j in jobs}
    for t in TYPES:
        cands = [j for j in range(bank.S) if stype[j] == t and oc["ours"][j] == "success"
                 and oc["norule"][j] == "collision" and j not in used]
        if cands:
            jobs.append(("2_rule_recovery", t, nearest_median(cands, length["norule"]), ("norule", "ours"),
                         "no-rule contact"))
    for j in range(bank.S):
        if oc["control"][j] == "success" and oc["ours"][j] != "success":
            jobs.append(("3_regressed", stype[j], j, ("control", "ours"), f"ours {oc['ours'][j]}"))

    out_dir = ROOT / args.out
    index = []
    for cat, t, sc, keys, note in jobs:
        rows = []
        for k in keys:
            fn, c, name = pols[k]
            tr, fl, ep = drive(bank, c, fn, sc)
            assert abs(ep["score"] - per[k]["score"][sc]) < 1e-3 and outcome(ep) == oc[k][sc], (cat, sc, k)
            rows.append({"key": k, "tr": tr, "fl": fl, "out": outcome(ep), "ep": ep,
                         "label": ROWS[k][0], "colour": ROWS[k][1]})
        token = bank.tokens[sc]
        header = f"{V.TYPE_LABEL_EN[t]}   ·   test scenario {token.split('_')[-1]}"
        d = out_dir / cat
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{t}_{'_'.join(r['key'] + '-' + r['out'] for r in rows)}_{token.split('_')[-1]}.gif"
        size = render(cfg, bank, sc, rows, header, path, args.speed)
        rec = {"category": cat, "situation": t, "token": token, "why": note, "gif": str(path.relative_to(ROOT)),
               "size_px": list(size), "speed": args.speed,
               "rows": [{"policy": r["key"], "outcome": r["out"], "score": round(r["ep"]["score"], 4),
                         "seconds": round(r["ep"]["length"] * cfg.dt, 1)} for r in rows]}
        index.append(rec)
        print(cat, t, token, " | ".join(f"{r['policy']} {r['outcome']} {r['score']:.3f} {r['seconds']}s"
                                        for r in rec["rows"]), "->", path.name, flush=True)
    (out_dir / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False))
    lines = ["| category | situation | scenario | why | rows (outcome, score, seconds) | file |", "|---|---|---|---|---|---|"]
    for r in index:
        rs = "<br>".join(f"{x['policy']}: {x['outcome']} {x['score']:.3f}, {x['seconds']} s" for x in r["rows"])
        lines.append(f"| {r['category']} | {r['situation']} | `{r['token']}` | {r['why']} | {rs} | `{Path(r['gif']).name}` |")
    (out_dir / "index.md").write_text("\n".join(lines) + "\n")
    print("index:", (out_dir / "index.json").relative_to(ROOT), f"({len(index)} GIFs)")


if __name__ == "__main__":
    main()
