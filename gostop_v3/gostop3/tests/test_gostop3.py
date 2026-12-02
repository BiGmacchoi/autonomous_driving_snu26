"""Regression checks for the GoStop V3 simulator. Run: python -m pytest -q gostop3/tests"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gostop3 import SimConfig, ScenarioBank, VecEnv, obs_dim   # noqa: E402
from gostop3 import synth   # noqa: E402
from gostop3.geometry import obb_overlap   # noqa: E402
from gostop3.policies import RULES   # noqa: E402
from gostop3.rollout import run_episodes   # noqa: E402
from gostop3.safety import KEEP_BRAKE, allowed_actions, masked_logits   # noqa: E402
from gostop3.synth import (DTYPE_COMPETE, DTYPE_LEAVE, DTYPE_NORMAL, DTYPE_YIELD, KIND_STOPPED, KIND_TRUCK,   # noqa: E402
                           TYPES, generate, make_split)

BRAKE, HOLD, GAS = 0, 1, 2
KEEP, RIGHT, LEFT = 0 * 3 + HOLD, 1 * 3 + HOLD, 2 * 3 + HOLD
SMALL = {t: (20 if t == "free" else 10) for t in TYPES}


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("data"))
    generate(d, counts=SMALL, seed=7, verbose=False)
    make_split(d, train=48, test=12)
    return ScenarioBank(d)


def test_generation_is_deterministic(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    generate(a, counts={t: 3 for t in TYPES}, seed=3, verbose=False)
    generate(b, counts={t: 3 for t in TYPES}, seed=3, verbose=False)
    za, zb = np.load(os.path.join(a, "scenarios.npz")), np.load(os.path.join(b, "scenarios.npz"))
    for k in ("v0", "x_exit", "car_lane", "car_x", "car_v"):
        assert np.array_equal(za[k], zb[k])


def test_scenario_ranges(bank):
    v0, x_exit, n = bank.v0.numpy(), bank.x_exit.numpy(), bank.n_lanes.numpy()
    assert (v0 >= synth.V0[0]).all() and (v0 <= synth.V0[1]).all()
    assert (x_exit == synth.X_EXIT).all() and (n == 3).all()
    lane, pres = bank.c_lane.numpy(), bank.c_present.numpy()
    assert (lane[pres] >= 0).all() and (lane[pres] < 3).all()
    st, kind, dtype = bank.stype.numpy(), bank.c_kind.numpy(), bank.c_dtype.numpy()
    # C: a stretch of lane 1 filled with stopped cars, reopening before 260 m
    acc = st == TYPES.index("accident")
    acc_lane = bank.acc_lane.numpy()
    assert set(acc_lane[acc].tolist()) <= set(synth.ACC_LANES) and (acc_lane[~acc] == -1).all()
    stopped = kind == KIND_STOPPED
    assert (stopped.sum(1)[acc] >= 4).all() and (stopped.sum(1)[~acc] == 0).all()
    assert (lane[stopped] == np.broadcast_to(acc_lane[:, None], lane.shape)[stopped]).all()
    acc_x, acc_end = bank.acc_x.numpy(), bank.acc_end.numpy()
    assert (acc_end[acc] <= synth.ACC_END_MAX + 1e-3).all() and (acc_end[acc] - acc_x[acc] >= synth.ACC_LEN[0] - 1e-3).all()
    # B: every queued driver has one of the three types; nobody else has a type
    jam = st == TYPES.index("jam")
    typed = dtype != DTYPE_NORMAL
    assert (typed.sum(1)[jam] >= 10).all() and (typed.sum(1)[~jam] == 0).all()
    assert (lane[typed] >= 1).all()
    assert set(np.unique(dtype[jam])) >= {DTYPE_LEAVE, DTYPE_YIELD, DTYPE_COMPETE}
    # D: zone before the exit, notice before the zone, only in cctv scenarios
    cctv = st == TYPES.index("cctv")
    x_cctv, x_notice = bank.x_cctv.numpy(), bank.x_notice.numpy()
    assert np.isnan(x_cctv[~cctv]).all() and np.isfinite(x_cctv[cctv]).all()
    assert (x_cctv[cctv] <= synth.X_EXIT).all() and (x_cctv[cctv] >= synth.X_EXIT - synth.CCTV_BEFORE_EXIT[1]).all()
    assert (x_cctv[cctv] - x_notice[cctv] >= synth.CCTV_NOTICE[0] - 1e-3).all()
    # E: a platoon of trucks in lane 1 that lies before the exit zone at t = 0
    pl = st == TYPES.index("platoon")
    trucks = kind == KIND_TRUCK
    assert (trucks.sum(1)[pl] >= synth.PLATOON_N[0]).all() and (trucks.sum(1)[~pl] == 0).all()
    assert (lane[trucks] == synth.PLATOON_LANE).all()
    x = bank.c_x.numpy()
    assert (np.where(trucks, x, -np.inf).max(1)[pl] + 0.5 * synth.TRUCK_L <= synth.X_EXIT - synth.PLATOON_HEAD_MARGIN + 1e-3).all()


def test_no_initial_overlap(bank):
    """Vehicles in the same lane never overlap at t = 0, and nobody sits on the ego."""
    cfg = SimConfig()
    env = VecEnv(bank, cfg, auto_reset=False)
    env.reset()
    h = obb_overlap(env.c_x[:, :, None], env.c_y[:, :, None], env.c_yaw[:, :, None], env.c_len[:, :, None], env.c_wid[:, :, None],
                    env.c_x[:, None, :], env.c_y[:, None, :], env.c_yaw[:, None, :], env.c_len[:, None, :], env.c_wid[:, None, :])
    h &= env.c_pres[:, :, None] & env.c_pres[:, None, :] & ~torch.eye(env.K, dtype=torch.bool)[None]
    assert not h.any()
    he = obb_overlap(env.x[:, None], env.y[:, None], env.yaw[:, None], cfg.veh.ego_l, cfg.veh.ego_w,
                     env.c_x, env.c_y, env.c_yaw, env.c_len, env.c_wid) & env.c_pres
    assert not he.any()


def test_obs_shape_and_bounds(bank):
    cfg = SimConfig()
    env = VecEnv(bank, cfg, auto_reset=False)
    o = env.reset()
    assert o.shape == (bank.S, obs_dim(cfg)) and obs_dim(cfg) == 32
    assert torch.isfinite(o).all()


def test_never_change_misses_every_exit(bank):
    cfg = SimConfig()
    r = run_episodes(bank, RULES["never_change"], np.arange(bank.S), cfg)
    assert r["reached"].sum() == 0 and r["success"].sum() == 0
    assert (r["missed"] + r["collision"] + r["timeout"] >= 1).all()


def test_stopped_vehicles_stay_put(bank):
    cfg = SimConfig()
    st = bank.stype.numpy()
    i = int(np.nonzero(st == TYPES.index("accident"))[0][0])
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[i], auto_reset=False)
    obs = env.reset([i])
    k = (env.c_kind[0] == KIND_STOPPED).nonzero()[:, 0]
    x0 = env.c_x[0, k].clone()
    for _ in range(50):
        obs, _, _, _ = env.step(torch.tensor([KEEP]))
    assert torch.allclose(env.c_x[0, k], x0) and (env.c_v[0, k] == 0).all()
    # the lane is usable again behind the stretch: a car placed after acc_end in that lane exists
    ks = ((env.c_lane[0] == env.acc_lane[0]) & (env.c_kind[0] != KIND_STOPPED)
          & (env.c_x[0] > env.acc_end[0])).nonzero()[:, 0]
    assert len(ks) > 0


def test_lane_change_takes_three_seconds_and_commits(bank):
    cfg = SimConfig()
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[0], auto_reset=False)
    env.reset([0])
    y0 = env.y.item()
    env.step(torch.tensor([RIGHT]))
    assert env.lc_active.item() and env.lane.item() == 1
    for _ in range(int(cfg.action.lc_duration / cfg.dt) - 2):
        env.step(torch.tensor([LEFT]))             # ignored while committed
    assert env.lc_active.item()
    env.step(torch.tensor([KEEP]))
    assert not env.lc_active.item()
    assert abs(env.y.item() - (y0 - cfg.road.lane_w)) < 1e-4


def test_control_group_succeeds_in_free_traffic(bank):
    cfg = SimConfig()
    st = bank.stype.numpy()
    ids = np.nonzero(st == TYPES.index("free"))[0]
    r = run_episodes(bank, RULES["current_gap"], ids, cfg)
    assert r["success"].sum() >= 0.65 * len(ids)


def test_episode_keys_consistent(bank):
    cfg = SimConfig()
    r = run_episodes(bank, RULES["gap_seeker"], np.arange(bank.S), cfg)
    assert ((r["reached"] + r["missed"] + r["timeout"] + r["collision"]) >= 1).all()
    assert (r["success"] <= r["reached"]).all()
    assert ((r["score"] == 0) >= (r["collision"] > 0)).all()           # any contact -> score 0
    assert ((r["score"] == 1) <= (r["success"] > 0)).all()             # a full score needs a clean success
    assert (r["score"] >= 0).all() and (r["score"] <= 1).all()
    assert (r["time_eff"] >= 0).all() and (r["time_eff"] <= 1).all()


def test_salt_zero_keeps_evaluation_draws():
    from gostop3.env import _hash_uniform
    m = (1 << 31) - 1
    g = torch.Generator().manual_seed(0)
    sc, t, k = (torch.randint(0, 2000, (500,), generator=g) for _ in range(3))
    for stream in (0, 1):
        h = ((sc * 73856093) ^ (t * 19349663) ^ (k * 83492791) ^ ((stream * 2654435761 + 0 * 97531) & m)) & m
        for _ in range(2):
            h = ((h ^ (h >> 16)) * 0x45d9f3b) & m
        old = (h ^ (h >> 16)).to(torch.float32) / float(m + 1)
        assert torch.equal(_hash_uniform(sc, t, k, stream, 0), old)
        assert torch.equal(_hash_uniform(sc, t, k, stream, 0, torch.zeros_like(sc)), old)


def _car_lane_history(bank, i, fresh, steps=300):
    cfg = SimConfig()
    env = VecEnv(bank, cfg, num_envs=2, scenario_ids=[i, i], auto_reset=False, fresh_draws=fresh)
    env.reset([i, i])
    hist = []
    for _ in range(steps):
        env.step(torch.tensor([KEEP, KEEP]))
        hist.append(env.c_lane.clone())
    return torch.stack(hist), env


def test_fresh_draws_vary_only_in_training(bank):
    i = int(np.nonzero(bank.stype.numpy() == TYPES.index("cctv"))[0][0])      # medium traffic, 0.03/s lane changes
    fixed, env0 = _car_lane_history(bank, i, fresh=False)
    assert (env0.salt == 0).all() and torch.equal(fixed[:, 0], fixed[:, 1])
    fresh, env1 = _car_lane_history(bank, i, fresh=True)
    assert env1.salt[0] != env1.salt[1] and (env1.salt > 0).all()
    assert not torch.equal(fresh[:, 0], fresh[:, 1])


def test_training_env_draws_new_salt_on_auto_reset(bank):
    cfg = SimConfig()
    env = VecEnv(bank, cfg, num_envs=8, auto_reset=True, fresh_draws=True)
    seen = set(env.salt.tolist())
    for _ in range(int(cfg.t_max / cfg.dt) + 1):
        _, _, done, _ = env.step(torch.full((8,), KEEP))
        seen |= set(env.salt[done].tolist())
    assert len(seen) == env.n_placed and env.n_placed > 8


def _first(bank, name):
    return int(np.nonzero(bank.stype.numpy() == TYPES.index(name))[0][0])


def _drive(bank, i, actions, cfg=None, fresh=False):
    cfg = cfg or SimConfig()
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[i], auto_reset=False, fresh_draws=fresh)
    env.reset([i])
    for a in actions:
        if not env.alive.item():
            break
        env.step(torch.tensor([a]))
    return env


def test_zone_violation_only_inside_zone(bank):
    """A lane change whose lane-line crossing (the ego's centre, lc_duration / 2 after the start) is
    inside the CCTV zone is a violation; one that crosses before the zone is not."""
    cfg = SimConfig()
    half = int(round(0.5 * cfg.action.lc_duration / cfg.dt))
    i = _first(bank, "cctv")
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[i], auto_reset=False)
    env.reset([i])
    assert not env.zone_known().item()
    x_cctv = env.x_cctv.item()
    while env.x.item() < x_cctv - 40.0 and env.alive.item():
        env.step(torch.tensor([KEEP]))
    env.step(torch.tensor([RIGHT]))
    assert env.lane.item() == 1
    for _ in range(half + 1):                     # past the crossing, which is still before the zone
        if env.alive.item():
            env.step(torch.tensor([KEEP]))
    assert not env.flag["violation"].item()
    while (env.x.item() < x_cctv or env.lc_active.item()) and env.alive.item():   # second change: inside the zone
        env.step(torch.tensor([KEEP]))
    if env.alive.item():
        assert env.zone_known().item()
        env.step(torch.tensor([RIGHT]))
        assert not env.flag["violation"].item()   # started, not yet crossed
        for _ in range(half + 1):
            if env.alive.item():
                env.step(torch.tensor([KEEP]))
        assert env.flag["violation"].item()


def test_zone_is_hidden_until_notice(bank):
    cfg = SimConfig()
    i = _first(bank, "cctv")
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[i], auto_reset=False)
    o = env.reset([i])
    known_col, dist_col, exit_col = 8, 9, 7
    assert o[0, known_col].item() == 0.0
    assert abs(o[0, dist_col].item() - o[0, exit_col].item()) < 1e-6       # deadline = the exit point
    while env.alive.item() and env.x.item() < env.x_notice.item():
        o, _, _, _ = env.step(torch.tensor([KEEP]))
    if env.alive.item():
        assert o[0, known_col].item() == 1.0 and o[0, dist_col].item() <= o[0, exit_col].item()


def test_nobody_changes_lanes_inside_zone(bank):
    cfg = SimConfig()
    i = _first(bank, "cctv")
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[i], auto_reset=False)
    env.reset([i])
    x_cctv = env.x_cctv.item()
    for _ in range(cfg.steps):
        if not env.alive.item():
            break
        inside_before = (env.c_x[0] >= x_cctv) & env.c_pres[0] & ~env.c_lc_active[0]
        env.step(torch.tensor([KEEP]))
        started = env.c_lc_active[0] & (env.c_lc_t[0] < cfg.dt + 1e-6)
        assert not (started & inside_before).any()


def test_driver_types_react_to_a_waiting_ego(bank):
    """Compared with a normal driver in the same place, a YIELD driver behind an ego waiting alongside
    opens the gap ahead of it and a COMPETE driver closes it."""
    cfg = SimConfig()
    i = _first(bank, "jam")

    def gap_after(dtype, steps=40):
        env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[i], auto_reset=False)
        env.reset([i])
        # park the ego alongside the first queued car in lane 1 that has a leader
        q = ((env.c_lane[0] == 1) & (env.c_x[0] > bank.x_jam[i])).nonzero()[:, 0]
        q = q[torch.argsort(env.c_x[0, q])]
        k, lead = int(q[0]), int(q[1])
        env.c_dtype[0] = DTYPE_NORMAL
        env.c_dtype[0, k] = dtype
        env.x[0] = env.c_x[0, k] + 5.0
        env.v[0] = env.c_v[0, k]
        env.v0[0] = env.c_v[0, k]
        env._occupancy()
        for _ in range(steps):
            a = env.cruise_speed_action()
            env.step(a)                                       # keep lane, hold the queue's speed
        return (env.c_x[0, lead] - env.c_x[0, k]).item()

    g_normal, g_yield, g_compete = gap_after(DTYPE_NORMAL), gap_after(DTYPE_YIELD), gap_after(DTYPE_COMPETE)
    assert g_yield > g_normal + 2.0
    assert g_compete < g_normal - 0.5


def test_leave_drivers_only_go_left(bank):
    cfg = SimConfig()
    i = _first(bank, "jam")
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[i], auto_reset=False)
    env.reset([i])
    lane0 = env.c_lane[0].clone()
    leave = env.c_dtype[0] == DTYPE_LEAVE
    moved_left = torch.zeros_like(leave)
    for _ in range(300):
        if not env.alive.item():
            break
        env.step(torch.tensor([KEEP]))
        moved_left |= env.c_lane[0] < lane0
        assert not (leave & (env.c_lane[0] > lane0)).any()
    assert (moved_left & leave).any()


def test_score_factors(bank):
    """The score: contact -> 0; danger or violation -> x0.2; missed -> x0.3; time factor 0.5 + 0.5 x efficiency when reached."""
    cfg = SimConfig()
    jc = cfg.judge
    i = _first(bank, "free")
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[i], auto_reset=False)
    env.reset([i])
    for _ in range(cfg.steps):
        _, _, done, info = env.step(torch.tensor([KEEP]))        # never changes lanes -> misses the exit
        if done.item():
            break
    ep = info["episode"]
    assert ep["missed"].item() == 1 and abs(ep["score"].item() - jc.missed_factor) < 1e-6
    r = run_episodes(bank, RULES["current_gap"], np.arange(bank.S), cfg)
    hit = r["collision"] > 0
    assert (r["score"][hit] == 0).all()
    ok = (r["success"] > 0)
    tf = lambda te: jc.time_floor + (1 - jc.time_floor) * te
    assert np.allclose(r["score"][ok], tf(r["time_eff"][ok]))
    risky = (r["collision"] == 0) & (r["reached"] > 0) & ((r["danger"] > 0) | (r["violation"] > 0))
    assert np.allclose(r["score"][risky], jc.risk_factor * tf(r["time_eff"][risky]))


def _car_pair_overlap(env):
    eye = torch.eye(env.K, dtype=torch.bool)[None]
    ov = obb_overlap(env.c_x[:, :, None], env.c_y[:, :, None], env.c_yaw[:, :, None], env.c_len[:, :, None], env.c_wid[:, :, None],
                     env.c_x[:, None, :], env.c_y[:, None, :], env.c_yaw[:, None, :], env.c_len[:, None, :], env.c_wid[:, None, :])
    return (ov & env.c_pres[:, :, None] & env.c_pres[:, None, :] & ~eye).any((1, 2))


def test_surrounding_cars_never_overlap(bank):
    """Traffic alone for the full 90 s (the ego parked far behind), and with the control group
    driving: no two surrounding vehicles ever overlap."""
    cfg = SimConfig()
    for mode in ("alone", "control"):
        env = VecEnv(bank, cfg, auto_reset=False)
        obs = env.reset()
        if mode == "alone":
            env.x[:] = -5000.0; env.v[:] = 0.0; env.v0[:] = 0.0; env._occupancy()
        for _ in range(cfg.steps):
            if not bool(env.alive.any()):
                break
            a = torch.zeros(env.num_envs, dtype=torch.long) if mode == "alone" else RULES["current_gap"](obs, env)
            obs, _, _, _ = env.step(a)
            assert not (_car_pair_overlap(env) & env.alive).any(), mode


def test_no_lane_change_across_the_separator(bank):
    """No surrounding car starts a change between lanes 2 and 3 that would end at or past the exit point."""
    cfg = SimConfig()
    env = VecEnv(bank, cfg, auto_reset=False)
    env.reset()
    env.x[:] = -5000.0; env.v[:] = 0.0; env.v0[:] = 0.0; env._occupancy()
    for _ in range(cfg.steps):
        lane0, x0, v0, len0 = env.c_lane.clone(), env.c_x.clone(), env.c_v.clone(), env.c_len.clone()
        env.step(torch.zeros(env.num_envs, dtype=torch.long))
        started = env.c_lc_active & (env.c_lc_t < cfg.dt + 1e-6) & (env.c_lane != lane0)
        across = (torch.minimum(env.c_lane, lane0) == 1) & (torch.maximum(env.c_lane, lane0) == 2)
        end_front = x0 + 0.5 * len0 + v0 * cfg.car.lc_duration
        assert not (started & across & (end_front >= env.x_exit[:, None])).any()


# ---------------------------------------------------------------- score, reward and gate agree

def _outcome_class(r):
    """0 success, 1 clean miss, 2 risky entry, 3 risky miss, 4 contact (the design doc's order)."""
    risky = (r["danger"] > 0) | (r["violation"] > 0)
    reached = r["reached"] > 0
    return np.where(r["collision"] > 0, 4, np.where(risky, np.where(reached, 2, 3), np.where(reached, 0, 1)))


def test_score_and_reward_rank_outcomes_alike(bank):
    """Every outcome class scores and earns strictly more than every worse class, in both the score and
    the episode return, on real episodes of several policies and on the bounds implied by the constants."""
    cfg = SimConfig()
    rows = [run_episodes(bank, RULES[n], np.arange(bank.S), cfg) for n in ("current_gap", "gap_seeker", "never_change")]
    cls = np.concatenate([_outcome_class(r) for r in rows])
    for key in ("score", "return"):
        v = np.concatenate([r[key] for r in rows])
        present = [c for c in range(5) if (cls == c).any()]
        for a, b in zip(present, present[1:]):
            assert v[cls == a].min() > v[cls == b].max(), (key, a, b)
    # bounds from the constants: progress in [0, 1.1], time efficiency in [0, 1], at most 10 lane changes
    rc, jc = cfg.reward, cfg.judge
    lc = 10 * rc.lane_change
    success = (rc.exit_bonus + lc, 1.1 + rc.exit_bonus + rc.exit_time_bonus)
    miss = (1.0 + rc.missed + lc, 1.1 + rc.missed)                    # a miss has passed the exit point
    risky_entry = (rc.exit_bonus + rc.danger + lc, 1.1 + rc.exit_bonus + rc.exit_time_bonus + rc.danger)
    risky_miss = (rc.missed + rc.danger + lc, 1.1 + rc.missed + rc.danger)
    contact = (rc.danger + rc.collision + lc, 1.1 + rc.collision)
    chain = [success, miss, risky_entry, risky_miss, contact]
    for hi, lo in zip(chain, chain[1:]):
        assert hi[0] > lo[1]
    scores = [jc.time_floor, jc.missed_factor, jc.risk_factor, jc.risk_factor * jc.missed_factor, 0.0]
    assert all(a > b for a, b in zip(scores, scores[1:]))


def test_simulator_pays_the_reward_as_defined(bank):
    """Step by step, the reward equals progress + exit (+4 + 4 x efficiency) + one risk penalty per
    episode + contact + lane-change cost, rebuilt from the simulator state."""
    cfg = SimConfig()
    rc, jc = cfg.reward, cfg.judge
    env = VecEnv(bank, cfg, auto_reset=False)
    obs = env.reset()
    for _ in range(cfg.steps):
        if not bool(env.alive.any()):
            break
        live = env.alive.clone()
        x0, nlc0 = env.x.clone(), env.acc["n_lc"].clone()
        risky0 = env.flag["danger"] | env.flag["violation"]
        reached0 = env.flag["reached"].clone()
        obs, r, done, info = env.step(RULES["gap_seeker"](obs, env))
        dx = env.x - x0
        t_now = env.t.to(torch.float32) * cfg.dt
        te = (1 - (t_now - env.x_exit / env.v_ref) / jc.time_allow).clamp(0, 1)
        reached_now = env.flag["reached"] & ~reached0
        risky_now = (env.flag["danger"] | env.flag["violation"]) & ~risky0
        hit_now = done & env.flag["collision"]
        exp = (rc.progress * dx / env.x_exit + (rc.exit_bonus + rc.exit_time_bonus * te) * reached_now
               + rc.danger * risky_now + rc.collision * hit_now + rc.lane_change * (env.acc["n_lc"] - nlc0))
        assert torch.allclose(r[live], exp[live].to(r.dtype), atol=1e-4)


# ---------------------------------------------------------------- the safety rule

def _obs_from_env(bank, n=None):
    cfg = SimConfig()
    env = VecEnv(bank, cfg, auto_reset=False)
    return cfg, env, env.reset()


def test_rule_never_removes_keep_lane_brake(bank):
    """Keep lane, -3.0 m/s^2 is always allowed, so the rule always leaves an action; also in crafted
    states where every other action is unsafe."""
    cfg, env, obs = _obs_from_env(bank)
    for _ in range(200):
        if not bool(env.alive.any()):
            break
        ok = allowed_actions(obs, cfg)
        assert ok[:, KEEP_BRAKE].all() and ok.any(1).all()
        obs, _, _, _ = env.step(torch.randint(0, cfg.n_actions, (env.num_envs,)))
    o = torch.zeros(1, obs.shape[1])
    o[0, 0] = 20.0 / cfg.road.v_limit                        # 20 m/s
    o[0, 17:24] = torch.tensor([1, 1, 1.0 / 50, 20.0 / 10, 0, 0, 0])   # a stopped car 1 m ahead
    for i0 in (10, 24):                                      # both neighbours: a car right beside the ego
        o[0, i0:i0 + 7] = torch.tensor([1, 1, 0.5 / 50, 0, 1, 0.5 / 50, 0])
    ok = allowed_actions(o, cfg)
    assert ok[0].tolist() == [True] + [False] * 8


def test_rule_removes_what_it_should(bank):
    """(a) a lane change toward a fast follower 8 m behind, (b) a lane change whose lane-line crossing
    (1.5 s later, 22.5 m at 15 m/s) would be at or after the known deadline and (c) holding speed toward
    a stopped car 20 m ahead at 15 m/s are removed; the same actions in a clear road, and a lane change
    whose crossing is still before the deadline, are kept. No action the shielded policy executes is one
    the rule removed."""
    cfg = SimConfig()
    base = torch.zeros(1, 32)
    base[0, 0] = 15.0 / cfg.road.v_limit
    for i0 in (10, 17, 24):
        base[0, i0] = 1.0                                     # three lanes exist, all empty
    assert allowed_actions(base, cfg).all()
    a = base.clone(); a[0, 24:31] = torch.tensor([1, 0, 0, 0, 1, 8.0 / 50, 6.0 / 10])
    ok = allowed_actions(a, cfg)[0]
    assert not ok[3:6].any() and ok[0:3].all() and ok[6:9].all()
    for ahead in (-1.0, 0.0, 20.0):                          # crossing at or after the deadline: removed
        b = base.clone(); b[0, 8] = 1.0; b[0, 9] = ahead / 100.0
        ok = allowed_actions(b, cfg)[0]
        assert ok[0:3].all() and not ok[3:9].any()
    b = base.clone(); b[0, 8] = 1.0; b[0, 9] = 25.0 / 100.0    # crossing 2.5 m before the deadline: kept
    assert allowed_actions(b, cfg)[0].all()
    c = base.clone(); c[0, 17:24] = torch.tensor([1, 1, 20.0 / 50, 15.0 / 10, 0, 0, 0])
    ok = allowed_actions(c, cfg)[0]
    assert ok[0] and not ok[1] and not ok[2]
    # executed actions on real states
    cfg, env, obs = _obs_from_env(bank)
    g = torch.Generator().manual_seed(0)
    for _ in range(300):
        if not bool(env.alive.any()):
            break
        ok = allowed_actions(obs, cfg)
        act = masked_logits(torch.randn(env.num_envs, cfg.n_actions, generator=g), ok).argmax(-1)
        assert ok.gather(1, act[:, None]).all()
        obs, _, _, _ = env.step(act)


def test_rule_reads_only_the_observation(bank):
    """The rule's input is the 32 observed values and the fixed configuration only: changing what the
    policy cannot see (driver types, a zone before its notice, random draws) leaves its output unchanged."""
    import inspect
    assert list(inspect.signature(allowed_actions).parameters) == ["obs", "cfg"]
    cfg = SimConfig()
    i = _first(bank, "jam")
    env = VecEnv(bank, cfg, num_envs=1, scenario_ids=[i], auto_reset=False)
    obs = env.reset([i])
    ok = allowed_actions(obs, cfg)
    env.c_dtype[:] = DTYPE_COMPETE
    env.x_cctv[:] = 150.0; env.x_notice[:] = 140.0          # a zone the ego has not been told about
    obs2 = env.observe()
    assert torch.equal(obs, obs2) and torch.equal(ok, allowed_actions(obs2, cfg))


@pytest.mark.parametrize("mask_train", [False, True])
def test_critic_warmup_keeps_the_policy_fixed(bank, mask_train):
    """During the critic warm-up only the critic learns, so the initial (BC) policy is exactly
    unchanged; once the warm-up is over the actor is trained as usual."""
    import copy
    from gostop3.ppo import ActorCritic, train_ppo
    cfg = SimConfig()
    torch.manual_seed(0)
    init = ActorCritic.for_cfg(cfg)
    envs, rollout = 16, 8
    batch = envs * rollout
    frozen = copy.deepcopy(init)
    train_ppo(bank, cfg, model=frozen, envs=envs, rollout=rollout, total_steps=2 * batch, critic_warmup=2,
              verbose=False, mask_train=mask_train)
    for p0, p in zip(init.actor.parameters(), frozen.actor.parameters()):
        assert torch.equal(p0, p.cpu())
    assert any(not torch.equal(c0, c.cpu()) for c0, c in zip(init.critic.parameters(), frozen.critic.parameters()))
    after = copy.deepcopy(init)
    train_ppo(bank, cfg, model=after, envs=envs, rollout=rollout, total_steps=3 * batch, critic_warmup=2,
              verbose=False, mask_train=mask_train)
    assert any(not torch.equal(p0, p.cpu()) for p0, p in zip(init.actor.parameters(), after.actor.parameters()))
