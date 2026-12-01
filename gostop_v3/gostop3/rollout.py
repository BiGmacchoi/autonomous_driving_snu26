"""Running whole episodes, and summarising them (after minisim/rollout.py)."""
import numpy as np
import torch

from .env import EPISODE_KEYS, VecEnv

BOOT_N = 10000
BOOT_SEED = 2026
EGO_COLS = 4          # x, y, yaw, v
CAR_COLS = 5          # x, y, yaw, v, present


def torch_policy(model):
    """The deterministic policy of a network: the most likely action."""
    def fn(obs, env):
        return model.act_greedy(obs)
    fn.__name__ = "model"
    return fn


def run_episodes(bank, policy, ids, cfg, record=False, chunk=512, seed=0):
    """One episode per scenario in ``ids``. Returns a dict of arrays, one entry per scenario.

    With ``record`` the trajectories are kept for drawing: ``traj`` has shape
    (n, steps+1, 4 + 5K): ego x, y, yaw, v; then for every vehicle slot x, y, yaw, v, present.
    The other drivers' random lane changes use ``seed`` so a scenario replays identically.
    """
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    n = len(ids)
    out = {k: np.full(n, np.nan, np.float64) for k in EPISODE_KEYS}
    traj = np.zeros((n, cfg.steps + 1, EGO_COLS + CAR_COLS * bank.K), np.float32) if record else None
    for a in range(0, n, chunk):
        sub = ids[a:a + chunk]
        env = VecEnv(bank, cfg, num_envs=len(sub), scenario_ids=sub, auto_reset=False, seed=seed)
        obs = env.reset(sub)
        last = 0
        if record:
            traj[a:a + len(sub), 0] = _state(env)
        for step in range(cfg.steps + 1):
            if not bool(env.alive.any()):
                break
            with torch.no_grad():
                u = policy(obs, env)
            obs, _, _, info = env.step(u)
            if record and step + 1 <= cfg.steps:
                traj[a:a + len(sub), step + 1] = _state(env)
                last = step + 1
            if "episode" in info:
                ep = info["episode"]
                j = ep["env_index"].cpu().numpy()
                for k in EPISODE_KEYS:
                    out[k][a + j] = ep[k].cpu().numpy()
        if record and last < cfg.steps:
            traj[a:a + len(sub), last + 1:] = traj[a:a + len(sub), last:last + 1]
    missing = np.isnan(out["at_fault"])
    if missing.any():
        raise RuntimeError(f"{int(missing.sum())} episodes never finished")
    if record:
        out["traj"] = traj
    return out


def _state(env):
    cars = torch.stack([env.c_x, env.c_y, env.c_yaw, env.c_v, env.c_pres.to(torch.float32)], -1)
    return torch.cat([torch.stack([env.x, env.y, env.yaw, env.v], -1), cars.reshape(env.num_envs, -1)],
                     -1).cpu().numpy()


def boot_ci(x, n=BOOT_N, seed=BOOT_SEED):
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        m = float(x.mean()) if len(x) else float("nan")
        return m, m
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summarize(res, mask=None):
    out = {}
    for k in EPISODE_KEYS:
        if k not in res:
            continue
        x = np.asarray(res[k], dtype=np.float64)
        if mask is not None:
            x = x[mask]
        valid = x[~np.isnan(x)]
        lo, hi = boot_ci(valid)
        out[k] = (float(valid.mean()) if len(valid) else float("nan"), lo, hi)
    return out


def lane_change_stats(bank, cfg, seconds=20.0):
    """Traffic alone (the ego parked far behind) for ``seconds``: per situation, the expected number
    of lane-change attempts (sum of every car's per-second probability x time) and the number of
    lane changes actually started, both per scenario (whole scene)."""
    from .synth import DTYPE_LEAVE, KIND_STOPPED, KIND_TRUCK, TYPES
    n = bank.S
    env = VecEnv(bank, cfg, num_envs=n, scenario_ids=np.arange(n), auto_reset=False)
    env.reset(np.arange(n))
    env.x[:] = -5000.0; env.v[:] = 0.0; env.v0[:] = 0.0; env._occupancy()
    can = env.c_pres & (env.c_kind != KIND_STOPPED) & (env.c_kind != KIND_TRUCK)
    for _ in range(int(round(seconds / cfg.dt))):
        env.step(torch.zeros(n, dtype=torch.long))
    st = bank.stype.cpu().numpy()
    a = {k: env.acc[k].cpu().numpy() for k in ("car_lc_try", "car_lc_random", "car_lc_forced")}
    return {t: {"attempts": float(a["car_lc_try"][st == i].mean()), "executed": float(a["car_lc_random"][st == i].mean()),
                "forced": float(a["car_lc_forced"][st == i].mean()),
                "cars": float(can.sum(1).float().cpu().numpy()[st == i].mean())} for i, t in enumerate(TYPES)}
