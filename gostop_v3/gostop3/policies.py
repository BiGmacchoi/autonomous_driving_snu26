"""Rule-based policies: the control group and the hand-written references.

Every policy is a callable ``policy(obs, env) -> action (N,)`` with action = lane * 3 + speed,
lane 0 keep / 1 go right / 2 go left, speed 0 brake / 1 hold / 2 accelerate. The rules read the
current state of the environment directly (positions and speeds *now*, nothing from the future),
which is exactly the information the observation carries. All of them move right whenever their
gap test on the next lane passes, one lane at a time, until they are in the rightmost lane.

    current_gap     the control group: go right as soon as the *current* front and rear bumper
                    gaps in the next lane exceed 10 m; it does not ask how the gaps evolve during
                    the 3 s lane change and never adjusts its speed to find or make a gap
    projected_gap   the headway rule written by hand: extrapolate the next lane's vehicles at
                    their current speeds over the lane change and require a time headway
    gap_seeker      projected_gap plus speed adjustment: when no gap is safe, match the next
                    lane's speed and drift towards the middle of the nearest usable gap
    never_change    keep the lane: a lower reference line (misses every exit)

The control group and the headway rule keep their speed with the environment's shared cruise
controller (``env.cruise_speed_action``), so they differ only in *when* they change lanes.
"""
import torch

from .env import BRAKE, GAS, HOLD, lane_neighbors, need_decel

LANE_KEEP, LANE_RIGHT, LANE_LEFT = 0, 1, 2
BASELINE_GAP = 10.0        # the control group's threshold [m]
PROJ_MARGIN = 4.0          # projected-gap rule: required gap = margin + headway * speed
PROJ_HEADWAY = 0.8
SEEK_MARGIN = 3.5          # gap-seeker: judge-like requirement, margin + closing * react + braking room
SEEK_DECEL = 2.5           # ... nobody behind would need to brake harder than this [m/s^2]
SEEK_MATCH = 1.0           # ... speed matched to the next lane within this [m/s]
SEEK_HEADWAY = 0.5         # ... and a following distance of margin + headway * v ahead [s]


def _want_right(env):
    return (env.lane < env.n_lanes - 1) & ~env.lc_active


def _command(env, go, speed=None):
    cmd = torch.where(go, torch.full_like(env.lane, LANE_RIGHT), torch.zeros_like(env.lane))
    return cmd * 3 + (env.cruise_speed_action() if speed is None else speed)


def never_change(obs, env):
    return _command(env, torch.zeros_like(env.lane, dtype=torch.bool))


def make_current_gap(threshold=BASELINE_GAP):
    """The control group: go right as soon as the *current* front and rear bumper gaps in the next
    lane exceed ``threshold``. The rule never asks how fast a gap is closing and never changes
    speed to find one, which is exactly what goes wrong in dense, slow or weaving traffic."""
    def policy(obs, env):
        fg, _, rg, _, _, _ = lane_neighbors(env, env.lane + 1)
        return _command(env, _want_right(env) & (fg > threshold) & (rg > threshold))
    policy.__name__ = "current_gap"
    return policy


def _projected_safe(env, margin=PROJ_MARGIN, headway=PROJ_HEADWAY):
    H = env.cfg.action.lc_duration
    fg, fc, rg, rc_, fv, rv = lane_neighbors(env, env.lane + 1)
    need_r = margin + headway * rv.clamp(min=0.0)
    need_f = margin + 0.5 * headway * env.v
    return ((fg > need_f) & (fg - fc * H > need_f) & (rg > need_r) & (rg - rc_ * H > need_r))


def make_projected_gap(margin=PROJ_MARGIN, headway=PROJ_HEADWAY):
    """The headway rule: the next lane's vehicles are extrapolated at their current speeds to the
    end of the lane change, and the gaps must stay above a time headway throughout."""
    def policy(obs, env):
        return _command(env, _want_right(env) & _projected_safe(env, margin, headway))
    policy.__name__ = "projected_gap"
    return policy


def make_gap_seeker(margin=SEEK_MARGIN, decel=SEEK_DECEL, match=SEEK_MATCH, headway=SEEK_HEADWAY):
    """projected_gap's idea with a judge-like test and speed adjustment. The next lane's gap is
    safe when, extrapolated over the lane change, the front gap stays above a following distance
    (margin + headway * v), the rear gap stays above the margin and nobody behind would need to
    brake harder than ``decel`` (the danger judge's own formula). While no gap is safe, the rule
    positions itself: it drops back behind a close leader, pulls ahead of a close follower, or lets
    a fast follower pass, then matches the lane's speed. The lead ahead is braked for only when a
    comfortable deceleration no longer suffices, so the rule does not brake hard inside a short
    gap it has just entered."""
    def policy(obs, env):
        cfg = env.cfg
        H = cfg.action.lc_duration
        react = cfg.judge.react_time
        v_lim = cfg.road.v_limit
        fg, fc, rg, rc_, fv, rv = lane_neighbors(env, env.lane + 1)
        want = _want_right(env)
        follow = margin + headway * env.v
        fg_end, rg_end = fg - fc * H, rg - rc_ * H
        safe = ((torch.minimum(fg, fg_end) > follow) & (torch.minimum(rg, rg_end) > margin)
                & (need_decel(rg_end, rc_, margin, react) < decel)
                & (need_decel(fg_end, fc, follow, 0.0) < decel))
        go = want & safe
        # positioning while no gap is safe
        has_f, has_r = torch.isfinite(fg), torch.isfinite(rg)
        rcp = rc_.clamp(min=0.0)
        need_r = margin + rcp * (H + react) + rcp ** 2 / (2.0 * decel)
        need_f = follow + fc.clamp(min=0.0) * H
        f_tight = has_f & (fg < need_f)
        r_tight = has_r & (rg < need_r)
        room_ahead = ~has_f | (fg > need_f + 10.0)
        room_behind = ~has_r | (rg > need_r + 10.0)
        v_lane = torch.where(has_f & has_r, 0.5 * (fv + rv), torch.where(has_f, fv, torch.where(has_r, rv, env.v)))
        want_v = v_lane
        want_v = torch.where(f_tight & room_behind, fv - 2.0, want_v)                       # drop back
        pull = r_tight & room_ahead & (rv + 2.0 <= v_lim)
        want_v = torch.where(pull, rv + 2.0, want_v)                                        # pull ahead
        let_pass = (r_tight & ~pull) | (f_tight & r_tight)
        want_v = torch.where(let_pass, torch.minimum(fv.clamp(max=v_lim), rv) - 3.0, want_v)   # let it pass
        waiting = torch.full_like(env.lane, HOLD)
        waiting = torch.where(env.v > want_v + 0.5, torch.full_like(waiting, BRAKE), waiting)
        waiting = torch.where(env.v < want_v - 0.5, torch.full_like(waiting, GAS), waiting)
        cruise = env.cruise_speed_action()
        speed = torch.where(want & ~safe, waiting, cruise)
        hold = torch.full_like(speed, HOLD)
        entering = go | env.lc_active
        speed = torch.where(entering & (speed != BRAKE), hold, speed)
        # brake for the lead ahead only when a comfortable deceleration no longer suffices
        lg, lc = env.ego_lead()
        must = lg < margin + headway * env.v + lc.clamp(min=0.0) ** 2 / (2.0 * decel)
        speed = torch.where(entering & ~must, torch.where(speed == BRAKE, hold, speed), speed)
        speed = torch.where(must, torch.full_like(speed, BRAKE), speed)
        return _command(env, go, speed)
    policy.__name__ = "gap_seeker"
    return policy


RULES = {
    "never_change": never_change,
    "current_gap": make_current_gap(),
    "projected_gap": make_projected_gap(),
    "gap_seeker": make_gap_seeker(),
}
CONTROL_GROUP = "current_gap"
