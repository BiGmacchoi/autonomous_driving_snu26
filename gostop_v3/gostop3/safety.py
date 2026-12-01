"""The safety rule (design doc, Instruction): it sits between the policy and the simulator and
removes, every 0.1 s, each of the nine actions that would

  (a) start a lane change that fails the judge's dangerous-change test at any time in the next
      4 s (the change itself plus the judge's 1 s window),
  (b) start a lane change whose lane-line crossing, lc_duration / 2 (1.5 s) later, would be at or
      after the known lane-change deadline (the CCTV zone), the ego held at its current speed, or
  (c) leave the ego unable to keep 2 m behind the nearest vehicle ahead in its lane if it then
      braked at 3 m/s^2.

It reads only the 32 observed values (``obs.py``) and holds every vehicle at its current speed.
"Keep lane, -3.0 m/s^2" (action 0) is never removed, so an allowed action always exists.
Ties between allowed actions go to the lower action index; index = lane * 3 + speed with lane
(keep, right, left) and speed (-3.0, 0, +1.5), i.e. keep, then right, then left, and within a lane
command the lower acceleration -- exactly the order ``argmax`` uses.
"""
import torch

from .obs import POS_SCALE, V_SCALE

# observation layout (obs.py)
I_V, I_LC_ACTIVE, I_KNOWN, I_DEADLINE = 0, 2, 8, 9
LEFT0, CUR0, RIGHT0 = 10, 17, 24          # lane blocks: exists, fp, fgap, fclose, rp, rgap, rclose
KEEP_BRAKE = 0
NEG = -1e9


def _block(obs, i0):
    b = obs[:, i0:i0 + 7]
    return {"exists": b[:, 0] > 0.5, "fp": b[:, 1] > 0.5, "fg": b[:, 2] * POS_SCALE, "fc": b[:, 3] * V_SCALE,
            "rp": b[:, 4] > 0.5, "rg": b[:, 5] * POS_SCALE, "rc": b[:, 6] * V_SCALE}


def _need_decel(gap, closing, margin, react):
    room = (gap - margin - closing.clamp(min=0.0) * react).clamp(min=0.1)
    return torch.where(closing > 0, closing ** 2 / (2.0 * room), torch.zeros_like(closing))


def lane_change_dangerous(lane, cfg, horizon=None):
    """(a): would a lane change into this lane fail the judge's test within ``horizon`` seconds,
    with every vehicle (the ego included) at its current speed?"""
    jc = cfg.judge
    horizon = cfg.action.lc_duration + jc.lc_window if horizon is None else horizon
    t = torch.arange(0.0, horizon + 1e-6, cfg.dt, device=lane["fg"].device)[None, :]     # (1, T)
    fg = lane["fg"][:, None] - lane["fc"][:, None] * t       # front closing = ego v - front v
    rg = lane["rg"][:, None] - lane["rc"][:, None] * t       # rear closing = rear v - ego v
    front_bad = lane["fp"][:, None] & (fg < jc.danger_gap)
    rear_need = _need_decel(rg, lane["rc"][:, None].expand_as(rg), jc.decel_margin, jc.react_time)
    rear_bad = lane["rp"][:, None] & ((rg < jc.danger_gap) | (rear_need > jc.danger_decel))
    return (front_bad | rear_bad).any(1)


def allowed_actions(obs, cfg):
    """(N, 9) bool: the actions the safety rule leaves to the policy."""
    n = obs.shape[0]
    acc = torch.as_tensor(cfg.action.acc_levels, dtype=obs.dtype, device=obs.device)       # (3,)
    n_acc = acc.numel()
    v = obs[:, I_V] * cfg.road.v_limit
    lc_active = obs[:, I_LC_ACTIVE] > 0.5
    # (b) the judge flags a change whose crossing (lc_duration / 2 after the start) is at or after x_cctv;
    # at the current speed the crossing lies v * lc_duration / 2 ahead of the ego
    deadline = obs[:, I_DEADLINE] * (2.0 * POS_SCALE)                                       # metres ahead
    past_deadline = (obs[:, I_KNOWN] > 0.5) & (deadline - v * 0.5 * cfg.action.lc_duration <= 0.0)
    jc = cfg.judge

    # (c) per acceleration: hold it for one step, then brake at |danger_decel| behind the current-lane leader
    cur = _block(obs, CUR0)
    fv = v - cur["fc"]
    v1 = (v[:, None] + acc[None, :] * cfg.dt).clamp(cfg.action.v_min, cfg.road.v_limit)     # (N, 3)
    g1 = cur["fg"][:, None] - (0.5 * (v[:, None] + v1) - fv[:, None]) * cfg.dt
    rel = (v1 - fv[:, None]).clamp(min=0.0)
    stop_need = rel ** 2 / (2.0 * jc.danger_decel)
    acc_bad = cur["fp"][:, None] & (stop_need > g1 - jc.decel_margin)                        # (N, 3)

    # (a), (b) per lane command; keep never starts a lane change
    lane_bad = torch.zeros(n, 3, dtype=torch.bool, device=obs.device)
    for cmd, i0 in ((1, RIGHT0), (2, LEFT0)):
        side = _block(obs, i0)
        starts = side["exists"] & ~lc_active
        lane_bad[:, cmd] = starts & (lane_change_dangerous(side, cfg) | past_deadline)

    bad = lane_bad[:, :, None] | acc_bad[:, None, :]                                          # (N, lane, speed)
    ok = ~bad.reshape(n, 3 * n_acc)
    ok[:, KEEP_BRAKE] = True
    return ok


def masked_logits(logits, ok):
    return torch.where(ok, logits, torch.full_like(logits, NEG))


def shielded_policy(model, cfg):
    """Evaluation: the most probable allowed action (argmax takes the lowest index on ties). Every
    step in which the rule changed the policy's own choice is counted in the episode's
    ``interventions``."""
    def fn(obs, env):
        with torch.no_grad():
            logits = model.actor(obs)
            a = masked_logits(logits, allowed_actions(obs, cfg)).argmax(-1)
            env.acc["interventions"] += ((a != logits.argmax(-1)) & env.alive).to(torch.float32)
        return a
    fn.__name__ = "model+rule"
    return fn
