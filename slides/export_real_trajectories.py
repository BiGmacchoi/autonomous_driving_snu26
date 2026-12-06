#!/usr/bin/env python3
"""Export exact 0.1s simulator trajectories & safety masks from gostop_v3 into slides/data/real_trajectories.js.

Every exported episode is run with seed=0 (exact Gate evaluation draws) and verified against
gostop_v3/runs/comparison.json to ensure 100% fidelity with the reported Gate scores and gate_gifs.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
GOSTOP = REPO / "gostop_v3"
sys.path.insert(0, str(GOSTOP))

from gostop3 import SimConfig, ScenarioBank, read_split  # noqa: E402
from gostop3.env import VecEnv, EPISODE_KEYS  # noqa: E402
from gostop3.obs import POS_SCALE, V_SCALE  # noqa: E402
from gostop3.policies import RULES, CONTROL_GROUP  # noqa: E402
from gostop3.ppo import ActorCritic  # noqa: E402
from gostop3.rollout import CAR_COLS, EGO_COLS, _state  # noqa: E402
from gostop3.safety import (  # noqa: E402
    _block, lane_change_dangerous, allowed_actions, masked_logits, shielded_policy,
    I_V, I_LC_ACTIVE, I_KNOWN, I_DEADLINE, LEFT0, CUR0, RIGHT0, KEEP_BRAKE,
)

FAIL_ORDER = ("collision", "danger", "violation", "timeout", "missed")


def outcome_of(d):
    if d["success"] > 0:
        return "success"
    return next((k for k in FAIL_ORDER if d[k] > 0), "missed")


def inspect_safety_step(obs_t, cfg):
    """Exact breakdown of safety.py Rules (a), (b), (c) for the single env step."""
    ok = allowed_actions(obs_t, cfg)[0].cpu().numpy().tolist()
    acc = torch.as_tensor(cfg.action.acc_levels, dtype=obs_t.dtype)
    v = obs_t[:, I_V] * cfg.road.v_limit
    lc_active = bool((obs_t[:, I_LC_ACTIVE] > 0.5)[0])
    known = bool((obs_t[:, I_KNOWN] > 0.5)[0])
    deadline = float((obs_t[:, I_DEADLINE] * (2.0 * POS_SCALE))[0])
    deadline_rem = deadline - float(v[0]) * 0.5 * cfg.action.lc_duration
    past_deadline = known and (deadline_rem <= 0.0)

    jc = cfg.judge
    cur = _block(obs_t, CUR0)
    fv = v - cur["fc"]
    v1 = (v[:, None] + acc[None, :] * cfg.dt).clamp(cfg.action.v_min, cfg.road.v_limit)
    g1 = cur["fg"][:, None] - (0.5 * (v[:, None] + v1) - fv[:, None]) * cfg.dt
    rel = (v1 - fv[:, None]).clamp(min=0.0)
    stop_need = rel ** 2 / (2.0 * jc.danger_decel)
    acc_bad = (cur["fp"][:, None] & (stop_need > g1 - jc.decel_margin))[0].cpu().numpy().tolist()

    side_info = {}
    for name, i0 in (("right", RIGHT0), ("left", LEFT0)):
        b = _block(obs_t, i0)
        exists = bool(b["exists"][0])
        bad_a = bool(lane_change_dangerous(b, cfg)[0]) if (exists and not lc_active) else False
        bad_b = bool(past_deadline) if (exists and not lc_active) else False
        side_info[name] = {
            "exists": exists,
            "bad_a": bad_a,
            "bad_b": bad_b,
            "fp": bool(b["fp"][0]),
            "fg": round(float(b["fg"][0]), 1) if bool(b["fp"][0]) else None,
            "rp": bool(b["rp"][0]),
            "rg": round(float(b["rg"][0]), 1) if bool(b["rp"][0]) else None,
            "rc": round(float(b["rc"][0]), 1) if bool(b["rp"][0]) else None,
        }

    # Build concise per-action reason code: 0=ok, 1=Rule a, 2=Rule b, 3=Rule c, 4=no lane
    reasons = []
    for l in range(3):
        for s in range(3):
            idx = l * 3 + s
            if idx == KEEP_BRAKE:
                reasons.append(0)
                continue
            r = 0
            if l == 1:
                if not side_info["right"]["exists"]:
                    r = 4
                elif side_info["right"]["bad_b"]:
                    r = 2
                elif side_info["right"]["bad_a"]:
                    r = 1
            elif l == 2:
                if not side_info["left"]["exists"]:
                    r = 4
                elif side_info["left"]["bad_b"]:
                    r = 2
                elif side_info["left"]["bad_a"]:
                    r = 1
            if r == 0 and acc_bad[s]:
                r = 3
            if ok[idx]:
                r = 0
            reasons.append(r)

    return {
        "r": reasons,                                # length 9 reason codes
        "lc": 1 if lc_active else 0,
        "kn": 1 if known else 0,
        "dr": round(deadline_rem, 1) if known else None,
        "fg": round(float(cur["fg"][0]), 1) if bool(cur["fp"][0]) else None,
        "rg_r": side_info["right"]["rg"],
        "rc_r": side_info["right"]["rc"],
    }


def rollout_episode(bank, cfg, fn, sc, model=None, record_safety=False):
    ids = np.array([sc])
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=ids, auto_reset=False, seed=0)
    obs = env.reset(ids)

    # Static per-car metadata for active cars in this scenario
    st0 = _state(env)[0]
    cars0 = st0[EGO_COLS:].reshape(bank.K, CAR_COLS)
    active_ks = [k for k in range(bank.K) if cars0[k, 4] > 0.5]
    car_meta = []
    for k in active_ks:
        car_meta.append([
            round(float(bank.c_length[sc, k]), 2),
            round(float(bank.c_width[sc, k]), 2),
            int(bank.c_kind[sc, k]),    # 0=car, 1=truck, 2=stopped
            int(bank.c_dtype[sc, k]),   # 0=normal, 1=leave, 2=yield, 3=compete
        ])

    frames = []
    safety_frames = []

    def pack_frame(st, env_ref):
        ex, ey, eyaw, ev = st[:EGO_COLS]
        cars = st[EGO_COLS:].reshape(bank.K, CAR_COLS)
        c_list = []
        for k in active_ks:
            cx, cy, cyaw = float(cars[k, 0]), float(cars[k, 1]), float(cars[k, 2])
            c_list.append([round(cx, 2), round(cy, 2), round(cyaw, 3)])
        return {
            "e": [round(float(ex), 2), round(float(ey), 2), round(float(eyaw), 3), round(float(ev), 2)],
            "f": [1 if bool(env_ref.flag["danger"][0]) else 0, 1 if bool(env_ref.flag["violation"][0]) else 0],
            "c": c_list,
        }

    frames.append(pack_frame(st0, env))
    ep = None
    for _ in range(cfg.steps + 1):
        if not bool(env.alive.any()):
            break
        with torch.no_grad():
            if record_safety and model is not None:
                logits = model.actor(obs)
                raw_a = int(logits.argmax(-1)[0])
                ok_mask = allowed_actions(obs, cfg)
                sh_a = int(masked_logits(logits, ok_mask).argmax(-1)[0])
                sinfo = inspect_safety_step(obs, cfg)
                sinfo["raw"] = raw_a
                sinfo["act"] = sh_a
                safety_frames.append(sinfo)
            u = fn(obs, env)
        obs, _, _, info = env.step(u)
        frames.append(pack_frame(_state(env)[0], env))
        if "episode" in info:
            ep = {k: float(info["episode"][k][0]) for k in EPISODE_KEYS}
    assert ep is not None, f"episode did not terminate for sc={sc}"
    if record_safety and safety_frames:
        safety_frames.append(safety_frames[-1])  # align with len(frames)

    return {
        "cars": car_meta,
        "frames": frames,
        "safety": safety_frames if record_safety else None,
        "out": outcome_of(ep),
        "score": round(ep["score"], 4),
        "seconds": round((len(frames) - 1) * cfg.dt, 1),
        "interventions": int(ep.get("interventions", 0)),
    }


def main():
    cfg = SimConfig()
    split = read_split(GOSTOP / "data" / "split.json")
    bank = ScenarioBank(GOSTOP / "data", sorted(split["test"]))
    model, ck = ActorCritic.load(GOSTOP / "runs" / "ppo_bc_dagger_r2.pt", device="cpu")
    model.eval()
    cfg_m = SimConfig.from_dict(ck["sim_cfg"])

    comp = json.loads((GOSTOP / "runs" / "comparison.json").read_text())
    assert comp["tokens"] == bank.tokens
    per_ctrl = comp["policies"][CONTROL_GROUP]["per_scenario"]
    per_ours = comp["policies"]["ppo_bc_dagger_r2"]["per_scenario"]

    ctrl_fn = RULES[CONTROL_GROUP]
    ours_fn = shielded_policy(model, cfg_m)

    # Export flagship real Gate test scenarios: 6 improved (A-E) + 2 regressed (for unified 3D failure review)
    targets = [
        ("free",       "gostop3_s15500512_00153", True),
        ("jam_col",    "gostop3_s15500512_01026", True),
        ("jam",        "gostop3_s15500512_00890", False),
        ("accident",   "gostop3_s15500512_00846", True),
        ("cctv",       "gostop3_s15500512_00470", True),
        ("platoon",    "gostop3_s15500512_01590", True),
        ("reg_col",       "gostop3_s15500512_01394", False),
        ("reg_missed",    "gostop3_s15500512_00197", False),
        ("fail_slowing",  "gostop3_s15500512_00510", False),
        ("fail_forecast", "gostop3_s15500512_01477", False),
    ]

    export = {"dt": cfg.dt, "lane_w": cfg.road.lane_w, "scenarios": {}}
    for key, tok, rec_s in targets:
        sc = bank.tokens.index(tok)
        r_ctrl = rollout_episode(bank, cfg, ctrl_fn, sc)
        r_ours = rollout_episode(bank, cfg_m, ours_fn, sc, model=model, record_safety=rec_s)

        # Verify 100% exact match with runs/comparison.json!
        assert abs(r_ctrl["score"] - per_ctrl["score"][sc]) < 1e-3, (key, "ctrl", r_ctrl["score"], per_ctrl["score"][sc])
        assert abs(r_ours["score"] - per_ours["score"][sc]) < 1e-3, (key, "ours", r_ours["score"], per_ours["score"][sc])

        xc = float(bank.x_cctv[sc])
        xn = float(bank.x_notice[sc])
        export["scenarios"][key] = {
            "token": tok,
            "stype": str(comp["stype"][sc]),
            "n_lanes": int(bank.n_lanes[sc]),
            "x_exit": round(float(bank.x_exit[sc]), 1),
            "x_cctv": None if math.isnan(xc) else round(xc, 1),
            "x_notice": None if math.isnan(xn) else round(xn, 1),
            "ctrl": r_ctrl,
            "ours": r_ours,
        }
        print(
            f"[VERIFIED] {key:8s} ({tok}) | "
            f"ctrl: {r_ctrl['out']:9s} {r_ctrl['score']:.3f} ({len(r_ctrl['frames'])}f) | "
            f"ours: {r_ours['out']:9s} {r_ours['score']:.3f} ({len(r_ours['frames'])}f, cars={len(r_ours['cars'])}, interv={r_ours['interventions']})"
        )

    out_path = REPO / "slides" / "data" / "real_trajectories.js"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "window.REAL_TRAJ = " + json.dumps(export, separators=(",", ":")) + ";\n"
    out_path.write_text(payload)
    print(f"Wrote {out_path} ({len(payload) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
