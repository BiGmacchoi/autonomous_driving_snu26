"""Expert-trajectory planner for behaviour cloning (training plan, step 1).

For every training scenario the other drivers' random draws are fixed (``VecEnv(seed=...)``,
``fresh_draws=False``), so the simulator itself is an exact model of the future, including how the
other drivers react to the ego. The planner searches a small family of rule-based drivers and keeps,
per scenario, the run with the highest score.

Every trajectory is produced by feeding the simulator one of the nine actions every 0.1 s, filtered
by the safety rule (``safety.allowed_actions``), so each label is an action the policy can output
and the rule will never remove.

The rule-based driver (``ParamDriver``) is described by five numbers per run:

    t1   earliest time [s] at which the first lane change (lane 0 -> 1) may start
    d2   earliest time [s] after the first change ends at which the second (1 -> 2) may start
    vA   target speed [m/s] while committed to lane 0
    vB   target speed [m/s] while committed to lane 1
    vC   target speed [m/s] while committed to lane 2 (the exit lane)
    tS   time [s] from which, while still committed to lane 0, the target speed becomes ...
    vA2  ... this one (slow down to drop back, then speed up into a gap, or the reverse);
         tS = 30 means never

Speed: accelerate below target - band, brake above target + band, else hold; always brake when the
lead ahead is closer than ``s0 + T v + closing^2 / (2 b)``. A lane change starts at the first step at
which it is wanted (time condition met) and allowed by the safety rule. Whatever the driver wants,
the executed action is the nearest allowed one: same lane command with a lower acceleration first,
then keep lane, and "keep, brake" (always allowed) last.

The existing rule policies (control, projected gap, gap seeker) run through the same filter and
compete as extra candidates, so the planner never does worse than the best of them.
"""
import math

import numpy as np
import torch

from .env import BRAKE, GAS, HOLD, VecEnv
from .policies import RULES
from .safety import allowed_actions

PARAMS = ("t1", "d2", "vA", "vB", "vC", "tS", "vA2")
LOW = np.array([0.0, 0.0, 2.0, 2.0, 8.0, 0.0, 2.0], np.float32)
HIGH = np.array([14.0, 12.0, 22.0, 22.0, 22.0, 30.0, 22.0], np.float32)
QUANT = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], np.float32)
NEVER = 30.0
RULE_NAMES = ("gap_seeker", "projected_gap", "current_gap")
SPEED_BAND = 0.4
FOLLOW_S0, FOLLOW_T, FOLLOW_B = 4.0, 1.0, 2.5


def quantize(p):
    return np.clip(np.round(p / QUANT) * QUANT, LOW, HIGH).astype(np.float32)


def filter_action(want, ok):
    """Nearest allowed action: same lane command with lower (or equal) acceleration, then keep lane
    with lower (or equal) acceleration, then action 0 (keep, brake), which is always allowed."""
    n = want.shape[0]
    lane, spd = want // 3, want % 3
    out = torch.zeros_like(want)
    done = torch.zeros(n, dtype=torch.bool, device=want.device)
    for cand_lane in ("same", "keep"):
        L = lane if cand_lane == "same" else torch.zeros_like(lane)
        for s in (2, 1, 0):
            a = L * 3 + s
            take = ~done & (s <= spd) & ok.gather(1, a[:, None])[:, 0]
            out = torch.where(take, a, out)
            done |= take
    return out


class ParamDriver:
    """Vectorised rule-based driver; row i of the environment uses parameter row i."""

    def __init__(self, params, rule_id=None, t_off=None):
        # params: (N, 7) tensor; rule_id: (N,) long, -1 = parametric driver, k = RULE_NAMES[k];
        # t_off: (N,) start time [s] of the driver (DAgger: it takes over from a student at t_off),
        # t1 and tS are measured from it
        self.p = params
        self.rule_id = rule_id
        self.t_off = t_off

    def __call__(self, obs, env):
        p = self.p
        dt = env.cfg.dt
        t_abs = env.t.to(torch.float32) * dt
        t = t_abs if self.t_off is None else t_abs - self.t_off
        right = env.n_lanes - 1
        lane = env.lane
        # lane-change wish
        first = (lane == 0) & (t >= p[:, 0])
        second = (lane == 1) & (t_abs - env.lc_end_t >= p[:, 1])
        want_lc = (lane < right) & ~env.lc_active & (first | second)
        # target speed by committed lane
        vA = torch.where(t >= p[:, 5], p[:, 6], p[:, 2])
        v_tgt = torch.where(lane == 0, vA, torch.where(lane == 1, p[:, 3], p[:, 4]))
        spd = torch.full_like(lane, HOLD)
        spd = torch.where(env.v < v_tgt - SPEED_BAND, torch.full_like(spd, GAS), spd)
        spd = torch.where(env.v > v_tgt + SPEED_BAND, torch.full_like(spd, BRAKE), spd)
        fg, close = env.ego_lead()
        must = fg < FOLLOW_S0 + FOLLOW_T * env.v + close.clamp(min=0.0) ** 2 / (2.0 * FOLLOW_B)
        spd = torch.where(must, torch.full_like(spd, BRAKE), spd)
        want = want_lc.to(torch.long) * 3 + spd
        if self.rule_id is not None and bool((self.rule_id >= 0).any()):
            for k, name in enumerate(RULE_NAMES):
                m = self.rule_id == k
                if bool(m.any()):
                    want = torch.where(m, RULES[name](obs, env), want)
        return filter_action(want, allowed_actions(obs, env.cfg))


def simulate(bank, cfg, scen, params, rule_id=None, seed=42, chunk=60000, record=False, device=None,
             prefix=None):
    """Run one episode per row. ``scen`` (N,) bank indices, ``params`` (N, 7) numpy.
    ``prefix`` = (actions (G, Tp) long tensor, group (N,) int array, t0 (G,) int array): row i first
    replays ``actions[group[i]]`` for ``t0[group[i]]`` steps (a student's trajectory; the world is
    deterministic, so this reproduces the student's state exactly), then the driver takes over.
    Returns a dict of numpy arrays (episode metrics + ``switches``) and, with ``record``, lists of
    per-row observation / action arrays (from step 0)."""
    scen = np.asarray(scen, np.int64)
    n = len(scen)
    keys = ("success", "score", "danger", "violation", "collision", "reached", "missed", "timeout",
            "time_eff", "t_exit", "length", "n_lc")
    out = {k: np.full(n, np.nan, np.float32) for k in keys}
    out["switches"] = np.zeros(n, np.float32)
    rec_obs, rec_act = ([None] * n, [None] * n) if record else (None, None)
    dev = device or bank.v0.device
    for a in range(0, n, chunk):
        sl = slice(a, min(n, a + chunk))
        ids = scen[sl]
        m = len(ids)
        env = VecEnv(bank, cfg, num_envs=m, scenario_ids=ids, auto_reset=False, seed=seed)
        obs = env.reset(ids)
        P = torch.as_tensor(params[sl], dtype=torch.float32, device=dev)
        R = None if rule_id is None else torch.as_tensor(rule_id[sl], dtype=torch.long, device=dev)
        if prefix is not None:
            PA, grp, T0 = prefix
            g = torch.as_tensor(grp[sl], dtype=torch.long, device=dev)
            t0 = torch.as_tensor(T0, dtype=torch.long, device=dev)[g]
            PA = PA.to(dev)
            drv = ParamDriver(P, R, t_off=t0.to(torch.float32) * cfg.dt)
        else:
            drv = ParamDriver(P, R)
        prev = torch.full((m,), -1, dtype=torch.long, device=dev)
        sw = torch.zeros(m, device=dev)
        o_buf, a_buf, alive_buf = [], [], []
        for _ in range(cfg.steps + 1):
            if not bool(env.alive.any()):
                break
            with torch.no_grad():
                act = drv(obs, env)
                if prefix is not None:
                    pre = PA[g, env.t.clamp(max=PA.shape[1] - 1)]
                    act = torch.where(env.t < t0, pre, act)
            live = env.alive.clone()
            sw += ((act != prev) & (prev >= 0) & live).to(torch.float32)
            prev = torch.where(live, act, prev)
            if record:
                o_buf.append(obs.cpu()); a_buf.append(act.cpu()); alive_buf.append(live.cpu())
            obs, _, _, info = env.step(act)
            if "episode" in info:
                ep = info["episode"]
                j = ep["env_index"].cpu().numpy() + a
                for k in keys:
                    out[k][j] = ep[k].cpu().numpy()
        out["switches"][sl] = sw.cpu().numpy()
        if record:
            O, A, L = torch.stack(o_buf, 1), torch.stack(a_buf, 1), torch.stack(alive_buf, 1)
            for i in range(m):
                k = L[i].nonzero(as_tuple=True)[0]
                rec_obs[a + i] = O[i, k].numpy()
                rec_act[a + i] = A[i, k].numpy().astype(np.int8)
        del env
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    if np.isnan(out["score"]).any():
        raise RuntimeError("some episodes never finished")
    if record:
        return out, rec_obs, rec_act
    return out


def sample_uniform(rng, k):
    return quantize(LOW + (HIGH - LOW) * rng.random((k, len(PARAMS)), dtype=np.float32))


def seed_designs(bank_v0):
    """Hand-picked starting designs: change as early as possible at the start speed, plus slow-down
    and speed-up variants (as a list of (5,) arrays, filled per scenario with its start speed)."""
    designs = []
    for t1 in (0.0, 2.0, 5.0):
        for d2 in (0.0, 2.0):
            for va in ("v0", 8.0, 14.0, 22.0):
                designs.append((t1, d2, va))
    return designs


def initial_population(bank, n_random, rng):
    """(S * (n_random + len(designs)), 5) params and the matching scenario index."""
    S = bank.S
    v0 = bank.v0.cpu().numpy()
    designs = seed_designs(v0)
    scen, P = [], []
    for s in range(S):
        P.append(sample_uniform(rng, n_random))
        D = np.array([[t1, d2, (v0[s] if va == "v0" else va), (v0[s] if va == "v0" else va), 22.0, NEVER,
                       (v0[s] if va == "v0" else va)] for t1, d2, va in designs], np.float32)
        P.append(quantize(D))
        scen.append(np.full(n_random + len(designs), s, np.int64))
    return np.concatenate(scen), np.concatenate(P)


def better(score_a, sw_a, score_b, sw_b, tol=1e-4):
    """Is candidate a better than b? Higher score; within ``tol`` fewer action switches."""
    return (score_a > score_b + tol) | ((np.abs(score_a - score_b) <= tol) & (sw_a < sw_b))


class Best:
    """Per-scenario best candidate so far."""

    def __init__(self, S):
        self.score = np.full(S, -1.0, np.float32)
        self.sw = np.full(S, 1e9, np.float32)
        self.params = np.zeros((S, len(PARAMS)), np.float32)
        self.rule = np.full(S, -1, np.int64)
        self.res = {}

    def update(self, scen, params, rule, res):
        order = np.lexsort((res["switches"], -res["score"], scen))   # by scenario, best first
        first = np.ones(len(order), bool)
        first[1:] = scen[order][1:] != scen[order][:-1]
        idx = order[first]
        s = scen[idx]
        upd = better(res["score"][idx], res["switches"][idx], self.score[s], self.sw[s])
        s, idx = s[upd], idx[upd]
        self.score[s] = res["score"][idx]
        self.sw[s] = res["switches"][idx]
        self.params[s] = params[idx]
        self.rule[s] = rule[idx]
        for k, v in res.items():
            self.res.setdefault(k, np.full(len(self.score), np.nan, np.float32))[s] = v[idx]
        return int(upd.sum())


def cem_population(scen_all, params_all, score_all, sw_all, rule_all, S, n_elite, n_new, rng, std_floor):
    """For every scenario: fit mean/std to its elite parametric candidates and sample ``n_new``."""
    par = rule_all < 0
    sc, P, sco, sw = scen_all[par], params_all[par], score_all[par], sw_all[par]
    order = np.lexsort((sw, -sco, sc))
    sc_o, P_o = sc[order], P[order]
    starts = np.searchsorted(sc_o, np.arange(S))
    ends = np.searchsorted(sc_o, np.arange(S), side="right")
    scen, newP = [], []
    for s in range(S):
        E = P_o[starts[s]:min(ends[s], starts[s] + n_elite)]
        mu, sd = E.mean(0), np.maximum(E.std(0), std_floor)
        Z = mu + sd * rng.standard_normal((n_new, len(PARAMS))).astype(np.float32)
        newP.append(quantize(Z))
        scen.append(np.full(n_new, s, np.int64))
    return np.concatenate(scen), np.concatenate(newP)
