"""The observation: what the policy may know at the current instant, in the ego's frame.

    ego:    speed, lateral offset, lane change active / progress / direction,
            lanes still to cross to the rightmost lane, number of lanes                  7
    exit:   distance to the exit point (from where the rightmost lane is separated)       1
    zone:   whether a lane-change deadline before the exit point is known (the CCTV
            notice has been passed), and the distance to the known deadline            2
    lanes:  for the lane to the left, the ego's (committed) lane and the lane to the right:
            lane exists; nearest vehicle ahead: present, bumper gap, closing speed;
            nearest vehicle behind: present, bumper gap, closing speed                  7 x 3
    time:   elapsed fraction of the episode                                              1

Future positions of the other vehicles, their desired speeds, driver types, lane-change
intentions and reaction model are deliberately not exposed, and neither is the CCTV zone before
the ego reaches the notice point: the policy must judge the 3 s lane change from current
positions and speeds alone.
"""
import torch

POS_SCALE = 50.0
V_SCALE = 10.0


def obs_dim(cfg):
    return 7 + 1 + 2 + 7 * 3 + 1


def _lane_feats(env, L):
    from .env import lane_neighbors
    fg, fc, rg, rc_, _, _ = lane_neighbors(env, L)
    exists = ((L >= 0) & (L < env.n_lanes)).to(torch.float32)
    fp, rp = torch.isfinite(fg).to(torch.float32), torch.isfinite(rg).to(torch.float32)
    cap = lambda g: torch.where(torch.isfinite(g), g, torch.full_like(g, 4.0 * POS_SCALE)) / POS_SCALE
    return torch.stack([exists, fp, cap(fg) * fp, fc / V_SCALE * fp, rp, cap(rg) * rp, rc_ / V_SCALE * rp], -1)


def build_obs(env, cfg):
    road = cfg.road
    lane_w = road.lane_w
    half = (env.n_lanes.to(torch.float32) * lane_w) / 2.0
    lc_dir = (env.lc_to - env.lc_from) / lane_w * env.lc_active.to(torch.float32)
    right = env.n_lanes - 1
    known = env.zone_known()
    deadline = torch.where(known, env.x_cctv, env.x_exit)
    parts = [
        (env.v / road.v_limit)[:, None],
        (env.y / half)[:, None],
        env.lc_active.to(torch.float32)[:, None],
        (env.lc_t / cfg.action.lc_duration)[:, None],
        lc_dir[:, None],
        ((right - env.lane).to(torch.float32) / 3.0)[:, None],
        (env.n_lanes.to(torch.float32) / 4.0)[:, None],
        ((env.x_exit - env.x) / (2.0 * POS_SCALE))[:, None],
        known.to(torch.float32)[:, None],
        ((deadline - env.x) / (2.0 * POS_SCALE))[:, None],
        _lane_feats(env, env.lane - 1),
        _lane_feats(env, env.lane),
        _lane_feats(env, env.lane + 1),
        (env.t.to(torch.float32) / cfg.steps)[:, None],
    ]
    return torch.cat(parts, -1)
