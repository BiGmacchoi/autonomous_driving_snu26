"""The step: a vectorised closed-loop environment over a bank of GoStop V3 scenarios.

One ``VecEnv`` drives the ego in ``num_envs`` scenarios at once on a three-lane road. Every
other vehicle reacts: it follows an intelligent driver model (IDM) on the nearest vehicle ahead in
the lane it occupies or is moving into, notices the ego in its lane only after a human reaction
time, and may change lanes itself (randomly with a per-second probability, or because its lane is
blocked by an accident) when its own safety check passes. Congested drivers have a type: LEAVE
tries to get out of the queue to the left, YIELD opens the gap in front of it for an ego waiting
alongside in the lane to its left, COMPETE closes that gap. Inside the CCTV zone (``x_cctv`` to the
end of the exit zone) other vehicles start no lane change; the ego learns of the zone at ``x_notice``,
and an ego lane change whose lane-line crossing (the ego's centre, ``lc_duration / 2`` after the
start) is at or after ``x_cctv`` is a violation. Nothing here loops over environments or vehicles.

Ego motion. The action is discrete: a lane command (0 keep, 1 go right, 2 go left) and a speed
change (brake / hold / accelerate, ``ActionConfig.acc_levels``); index = lane * 3 + speed.
Longitudinally ``v' = clip(v + a dt, 0, v_limit)``, ``x' = x + (v + v') dt / 2``. A lane change,
once started, moves the car laterally over ``lc_duration`` seconds along a smoothstep profile and
cannot be aborted; the heading follows the velocity vector, so a car mid-change is a tilted box.

An episode ends at the first contact, when the exit is reached (the ego passes the exit point
settled in the rightmost lane, which is separated from the other lanes from there on), when the exit is missed (the ego's
front passes the exit point in another lane or mid lane change), or after ``t_max`` seconds. The drive succeeds when there was no contact, no dangerous
lane change, no violation and the exit was reached.
"""
import math

import torch

from .config import LMAX
from .geometry import obb_overlap
from .obs import build_obs
from .synth import DTYPE_COMPETE, DTYPE_LEAVE, DTYPE_YIELD, KIND_STOPPED

EPISODE_KEYS = ("success", "at_fault", "collision", "danger", "violation", "reached", "missed", "timeout", "score",
                "time_eff", "t_exit", "t_ref", "progress", "n_lc", "hard_brake", "v_min_ego", "car_lc",
                "return", "length", "interventions")
BRAKE, HOLD, GAS = 0, 1, 2    # speed part of an action
INF = float("inf")


def _smoothstep(u):
    u = u.clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _idm(v, v_des, gap, v_lead, has_lead, p, s0=None, T=None, a_max=None):
    """IDM acceleration for a batch of followers; ``gap`` is bumper to bumper. ``s0``, ``T`` and
    ``a_max`` override the configured parameters (the COMPETE driver type)."""
    s0 = p.s0 if s0 is None else s0
    T = p.T if T is None else T
    a_max = p.a_max if a_max is None else a_max
    dv = v - v_lead
    s_star = s0 + (v * T + v * dv / (2.0 * math.sqrt(a_max * p.b_comf))).clamp(min=0.0)
    a_free = a_max * (1.0 - (v / v_des.clamp(min=0.1)) ** 4)
    a_int = a_max * (s_star / gap.clamp(min=0.5)) ** 2
    return torch.where(has_lead, a_free - a_int, a_free).clamp(p.a_min, a_max)


def need_decel(gap, closing, margin, react):
    """Deceleration a follower needs to stop closing in on a vehicle ``gap`` metres ahead while
    keeping ``margin`` metres, after first driving on for its reaction time (RSS-style)."""
    room = (gap - margin - closing.clamp(min=0.0) * react).clamp(min=0.1)
    return torch.where(closing > 0, closing ** 2 / (2.0 * room), torch.zeros_like(closing))


def _hash_uniform(sc, t, k, stream, seed, salt=0):
    """Deterministic uniforms in [0, 1) per (scenario, step, vehicle, stream): the other drivers'
    random draws do not depend on how scenarios are batched, so a replay reproduces a run.
    ``salt`` (per episode) gives a repeated scenario new draws; salt 0 is the evaluation stream."""
    m = (1 << 31) - 1
    h = ((sc * 73856093) ^ (t * 19349663) ^ (k * 83492791) ^ ((stream * 2654435761 + seed * 97531) & m)
         ^ (((salt & m) * 2246822519) & m)) & m
    for _ in range(2):
        h = ((h ^ (h >> 16)) * 0x45d9f3b) & m
    h = h ^ (h >> 16)
    return h.to(torch.float32) / float(m + 1)


def lane_neighbors(env, L):
    """The ego's nearest vehicles ahead and behind in lane ``L`` (N,) (occupying it or moving into
    it). Returns front_gap, front_closing, rear_gap, rear_closing, front_v, rear_v (bumper gaps;
    +inf and 0 when absent). An invalid lane index has no vehicles."""
    valid = (L >= 0) & (L < LMAX)
    Lc = L.clamp(0, LMAX - 1)
    m = torch.gather(env.c_care, 2, Lc[:, None, None].expand(-1, env.K, 1))[:, :, 0] & valid[:, None]
    dx = env.c_x - env.x[:, None]
    gap = dx.abs() - 0.5 * (env.cfg.veh.ego_l + env.c_len)
    inf = torch.full_like(gap, INF)
    fg, fi = torch.where(m & (dx >= 0), gap, inf).min(1)
    rg, ri = torch.where(m & (dx < 0), gap, inf).min(1)
    fv = torch.gather(env.c_v, 1, fi[:, None])[:, 0]
    rv = torch.gather(env.c_v, 1, ri[:, None])[:, 0]
    f_close = torch.where(torch.isfinite(fg), env.v - fv, torch.zeros_like(fg))
    r_close = torch.where(torch.isfinite(rg), rv - env.v, torch.zeros_like(rg))
    return fg, f_close, rg, r_close, fv, rv


class VecEnv:
    def __init__(self, bank, cfg, num_envs=None, scenario_ids=None, auto_reset=True, seed=0,
                 fresh_draws=False):
        """``fresh_draws=True`` (training) gives every episode its own draws for the other drivers'
        lane changes, so a scenario met again plays out differently. ``False`` (evaluation, replay)
        keeps one fixed draw per (scenario, step, vehicle)."""
        self.bank, self.cfg = bank, cfg
        self.device = bank.v0.device
        self.pool = (torch.arange(bank.S, device=self.device) if scenario_ids is None
                     else torch.as_tensor(scenario_ids, dtype=torch.long, device=self.device))
        self.num_envs = int(num_envs) if num_envs else int(self.pool.numel())
        self.auto_reset = auto_reset
        self.gen = torch.Generator().manual_seed(seed)
        self.seed = int(seed)
        self.ep_count = 0
        self.fresh_draws = bool(fresh_draws)
        self.n_placed = 0                     # episodes started so far (source of the per-episode salt)
        self.K = bank.K
        n, dev = self.num_envs, self.device
        f = lambda *s: torch.zeros(n, *s, device=dev)
        b = lambda *s: torch.zeros(n, *s, dtype=torch.bool, device=dev)
        li = lambda *s: torch.zeros(n, *s, dtype=torch.long, device=dev)
        self.sc, self.t = li(), li()
        self.salt = li()                      # 0 = evaluation draws; >0 = this episode's own draws
        self.alive = torch.ones(n, dtype=torch.bool, device=dev)
        # road
        self.n_lanes, self.acc_lane = li(), li()
        self.lane_y_tab = f(LMAX)             # centre line of every lane slot (NaN-free; invalid = 1e4)
        self.lane_ok = b(LMAX)                # which slots exist on this road
        self.x_exit, self.acc_x, self.acc_end, self.v_ref = f(), f(), f(), f()
        self.x_cctv, self.x_notice = f(), f()      # CCTV zone start and notice point (1e4 = none)
        # ego
        self.x, self.y, self.yaw, self.v, self.v0 = f(), f(), f(), f(), f()
        self.lane = li()                      # committed lane
        self.lc_active, self.lc_t, self.lc_from, self.lc_to = b(), f(), f(), f()
        self.lc_end_t, self.lc_min_gap, self.lc_max_need, self.lc_flagged = f(), f(), f(), b()
        self.in_lane_t = f(LMAX)              # how long the ego has occupied each lane slot [s]
        # other vehicles
        K = self.K
        self.c_lane, self.c_kind, self.c_dtype = li(K), li(K), li(K)
        self.c_x, self.c_y, self.c_yaw, self.c_v, self.c_vdes, self.c_a = f(K), f(K), f(K), f(K), f(K), f(K)
        self.c_len, self.c_wid, self.c_plc = f(K), f(K), f(K)
        self.c_pres, self.c_lc_active = b(K), b(K)
        self.c_lc_t, self.c_lc_from, self.c_lc_to = f(K), f(K), f(K)
        self.c_occ, self.c_care = b(K, LMAX), b(K, LMAX)
        self.ego_occ, self.ego_care = b(LMAX), b(LMAX)
        # bookkeeping
        self.flag = {k: b() for k in ("collision", "at_fault", "danger", "violation", "reached", "missed", "timeout")}
        self.acc = {k: f() for k in ("return", "n_lc", "t_exit", "hard_brake", "v_min_ego", "car_lc",
                                      "car_lc_try", "car_lc_random", "car_lc_forced", "interventions")}
        self.reset()

    # ------------------------------------------------------------------ reset
    def _sample(self, k):
        j = torch.randint(int(self.pool.numel()), (k,), generator=self.gen)
        return self.pool[j.to(self.device)]

    def reset(self, ids=None):
        if ids is None:
            if self.auto_reset:
                ids = self._sample(self.num_envs)
            else:
                if int(self.pool.numel()) != self.num_envs:
                    raise ValueError("auto_reset=False needs one scenario per environment")
                ids = self.pool
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        self._place(torch.arange(self.num_envs, device=self.device), ids)
        return self.observe()

    def _lane_y(self, n_lanes, i):
        """Centre line of lane index ``i`` (tensors) on roads with ``n_lanes`` lanes."""
        w = self.cfg.road.lane_w
        return (n_lanes.to(torch.float32) - 1.0) / 2.0 * w - i.to(torch.float32) * w

    def _place(self, idx, sc):
        b, cfg, road = self.bank, self.cfg, self.cfg.road
        self.sc[idx] = sc
        self.t[idx] = 0
        if self.fresh_draws:
            k = int(idx.numel())
            self.salt[idx] = self.n_placed + 1 + torch.arange(k, device=self.device)
            self.n_placed += k
        n = b.n_lanes[sc]
        self.n_lanes[idx] = n
        self.acc_lane[idx] = b.acc_lane[sc]
        self.x_exit[idx] = b.x_exit[sc]
        self.acc_x[idx] = torch.nan_to_num(b.acc_x[sc], nan=1e4)
        self.acc_end[idx] = torch.nan_to_num(b.acc_end[sc], nan=1e4)
        self.x_cctv[idx] = torch.nan_to_num(b.x_cctv[sc], nan=1e4)
        self.x_notice[idx] = torch.nan_to_num(b.x_notice[sc], nan=1e4)
        self.v_ref[idx] = b.v_ref[sc]
        slots = torch.arange(LMAX, device=self.device)[None]
        ok = slots < n[:, None]
        self.lane_ok[idx] = ok
        self.lane_y_tab[idx] = torch.where(ok, self._lane_y(n[:, None], slots), torch.full_like(ok, 1e4, dtype=torch.float32))
        # ego
        self.x[idx] = 0.0
        y0 = self._lane_y(n, torch.zeros_like(n))
        self.y[idx] = y0
        self.yaw[idx] = 0.0
        self.v[idx] = b.v0[sc]
        self.v0[idx] = b.v0[sc]
        self.lane[idx] = 0
        self.lc_active[idx] = False
        self.lc_t[idx] = 0.0
        self.lc_from[idx] = y0
        self.lc_to[idx] = y0
        self.lc_end_t[idx] = -1e9
        self.lc_min_gap[idx] = INF
        self.lc_max_need[idx] = 0.0
        self.lc_flagged[idx] = False
        self.in_lane_t[idx] = 0.0
        # other vehicles
        self.c_lane[idx] = b.c_lane[sc].clamp(min=0)
        self.c_kind[idx] = b.c_kind[sc]
        self.c_dtype[idx] = b.c_dtype[sc]
        self.c_pres[idx] = b.c_present[sc]
        self.c_x[idx] = b.c_x[sc]
        self.c_y[idx] = self._lane_y(n[:, None], b.c_lane[sc].clamp(min=0))
        self.c_yaw[idx] = 0.0
        self.c_v[idx] = b.c_v[sc]
        self.c_vdes[idx] = b.c_vdes[sc]
        self.c_a[idx] = 0.0
        self.c_len[idx] = b.c_length[sc]
        self.c_wid[idx] = b.c_width[sc]
        self.c_plc[idx] = b.c_p_lc[sc]
        self.c_lc_active[idx] = False
        self.c_lc_t[idx] = 0.0
        self.c_lc_from[idx] = self.c_y[idx]
        self.c_lc_to[idx] = self.c_y[idx]
        self.alive[idx] = True
        for v in self.flag.values():
            v[idx] = False
        for k, v in self.acc.items():
            v[idx] = float("nan") if k.startswith("t_") else 0.0
        self.acc["v_min_ego"][idx] = b.v0[sc]
        self._occupancy()

    # ------------------------------------------------------------------ occupancy
    def _occupancy(self):
        """Which lane slots every vehicle occupies (by position) or is moving into (committed)."""
        ov = self.cfg.car.lane_overlap
        slots = torch.arange(LMAX, device=self.device)
        self.c_occ = ((self.c_y[:, :, None] - self.lane_y_tab[:, None, :]).abs() < ov) & self.c_pres[:, :, None]
        self.c_care = self.c_occ | ((self.c_lane[:, :, None] == slots[None, None]) & self.c_pres[:, :, None])
        self.ego_occ = ((self.y[:, None] - self.lane_y_tab).abs() < ov) & self.lane_ok
        self.ego_care = self.ego_occ | (self.lane[:, None] == slots[None])

    # ------------------------------------------------------------------ CCTV zone
    def zone_known(self):
        """Does the ego know about the CCTV zone (a zone exists and the notice point is passed)?"""
        exists = self.x_cctv < 9e3
        if not self.cfg.zone.hidden_before_notice:
            return exists
        return exists & (self.x >= self.x_notice)

    # ------------------------------------------------------------------ observation
    def observe(self):
        return build_obs(self, self.cfg)

    # ------------------------------------------------------------------ speed controller
    def ego_lead(self):
        """Nearest vehicle ahead of the ego in any lane it occupies or is moving into."""
        rel = (torch.einsum("nl,nkl->nk", self.ego_care.float(), self.c_occ.float()) > 0) & self.c_pres
        dx = self.c_x - self.x[:, None]
        gap = dx - 0.5 * (self.cfg.veh.ego_l + self.c_len)
        fg, fi = torch.where(rel & (dx > 0), gap, torch.full_like(gap, INF)).min(1)
        fv = torch.gather(self.c_v, 1, fi[:, None])[:, 0]
        return fg, torch.where(torch.isfinite(fg), self.v - fv, torch.zeros_like(fg))

    def cruise_speed_action(self):
        """The rule policies' speed action: cruise at v0, brake behind a close lead."""
        sp = self.cfg.speed
        fg, f_close = self.ego_lead()
        desired = sp.lead_s0 + self.v * sp.lead_T + f_close.clamp(min=0.0) ** 2 / (2.0 * sp.lead_decel)
        brake = fg < desired
        gas = (~brake) & (self.v < self.v0 - sp.cruise_tol)
        act = torch.full_like(self.lane, HOLD)
        act = torch.where(gas, torch.full_like(act, GAS), act)
        return torch.where(brake, torch.full_like(act, BRAKE), act)

    # ------------------------------------------------------------------ other vehicles' lane changes
    def _car_target_safe(self, T, valid):
        """Would car i's lane change into lane ``T`` (N, K) pass its own safety check now?"""
        cc, K = self.cfg.car, self.K
        Tc = T.clamp(0, LMAX - 1)
        care_t = self.c_care.permute(0, 2, 1)                                     # (N, L, Kj)
        rel = torch.gather(care_t, 1, Tc[:, :, None].expand(-1, -1, K))           # (N, Ki, Kj)
        eye = torch.eye(K, dtype=torch.bool, device=self.device)[None]
        rel = rel & ~eye & self.c_pres[:, None, :] & valid[:, :, None]
        dx = self.c_x[:, None, :] - self.c_x[:, :, None]                          # x_j - x_i
        gap = dx.abs() - 0.5 * (self.c_len[:, :, None] + self.c_len[:, None, :])
        inf = torch.full_like(gap, INF)
        fg, fi = torch.where(rel & (dx > 0), gap, inf).min(2)
        rg, ri = torch.where(rel & (dx <= 0), gap, inf).min(2)
        fv = torch.gather(self.c_v[:, None, :].expand(-1, K, -1), 2, fi[:, :, None])[:, :, 0]
        rv = torch.gather(self.c_v[:, None, :].expand(-1, K, -1), 2, ri[:, :, None])[:, :, 0]
        # the ego counts as a vehicle in lane T
        erel = torch.gather(self.ego_care, 1, Tc) & valid
        edx = self.x[:, None] - self.c_x
        egap = edx.abs() - 0.5 * (self.c_len + self.cfg.veh.ego_l)
        e_ahead, e_behind = erel & (edx > 0), erel & (edx <= 0)
        fv = torch.where(e_ahead & (egap < fg), self.v[:, None].expand_as(fv), fv)
        fg = torch.where(e_ahead, torch.minimum(fg, egap), fg)
        rv = torch.where(e_behind & (egap < rg), self.v[:, None].expand_as(rv), rv)
        rg = torch.where(e_behind, torch.minimum(rg, egap), rg)
        v = self.c_v
        safe = ((fg > cc.safe_front_s0 + cc.safe_front_T * v) & (rg > cc.safe_rear_gap)
                & (need_decel(fg, v - fv, cc.s0, 0.0) < cc.safe_decel)
                & (need_decel(rg, rv - v, cc.s0, cc.react_time) < cc.safe_decel))
        return safe & valid

    def _simultaneous_conflict(self, start, target):
        """Two cars that start into the same lane in the same step do not see each other in their
        safety checks. For every such pair, the rear car is held back (it may try again next step)
        unless it would also have passed the check with the front car already in the lane."""
        cc = self.cfg.car
        both = start[:, :, None] & start[:, None, :] & (target[:, :, None] == target[:, None, :])
        both &= ~torch.eye(self.K, dtype=torch.bool, device=self.device)[None]
        dx = self.c_x[:, None, :] - self.c_x[:, :, None]                          # x_j - x_i
        ks = torch.arange(self.K, device=self.device)
        j_ahead = (dx > 0) | ((dx == 0) & (ks[None, None, :] < ks[None, :, None]))   # j is the front car of (i, j)
        gap = dx.abs() - 0.5 * (self.c_len[:, :, None] + self.c_len[:, None, :])
        v_i = self.c_v[:, :, None].expand_as(gap)
        v_j = self.c_v[:, None, :].expand_as(gap)
        ok = ((gap > cc.safe_front_s0 + cc.safe_front_T * v_i) & (gap > cc.safe_rear_gap)
              & (need_decel(gap, v_i - v_j, cc.s0, cc.react_time) < cc.safe_decel))
        return (both & j_ahead & ~ok).any(2)                                       # i is a rear car in conflict

    def _car_lane_changes(self, live):
        cc, dt = self.cfg.car, self.cfg.dt
        N, K = self.num_envs, self.K
        n = self.n_lanes[:, None]
        movable = self.c_pres & ~self.c_lc_active & (self.c_kind != KIND_STOPPED) & live[:, None]
        # forced: the lane is blocked ahead (accident)
        blocked = ((self.c_lane == self.acc_lane[:, None]) & (self.c_x < self.acc_x[:, None])
                   & (self.acc_x[:, None] - self.c_x < cc.forced_dist))
        ks = torch.arange(K, device=self.device)[None]
        u = lambda stream: _hash_uniform(self.sc[:, None], self.t[:, None], ks, stream, self.seed, self.salt[:, None])
        is_leave = self.c_dtype == DTYPE_LEAVE
        p_lc = torch.where(is_leave, torch.full_like(self.c_plc, cc.leave_p_lc), self.c_plc)
        in_zone = self.c_x >= self.x_cctv[:, None]                 # nobody changes lanes inside the CCTV zone
        tries = movable & (u(0) < p_lc * dt) & ~in_zone                 # random attempts (bookkeeping)
        wants = movable & ((u(0) < p_lc * dt) | blocked) & ~in_zone
        sign = torch.where(u(1) < 0.5, -1, 1)
        sign = torch.where(is_leave, torch.full_like(sign, -1), sign)   # LEAVE drivers go left, out of the queue
        t1 = self.c_lane + sign
        t2 = self.c_lane - sign
        # the separator: from the exit point on the rightmost lane is cut off from the lane next to
        # it, so a change between those two lanes must be finished before the front bumper gets there
        def separator_ok(T):
            pair = (torch.minimum(self.c_lane, T) == n - 2) & (torch.maximum(self.c_lane, T) == n - 1)
            end_front = self.c_x + 0.5 * self.c_len + self.c_v * cc.lc_duration
            return ~pair | (end_front < self.x_exit[:, None])
        valid1 = wants & (t1 >= 0) & (t1 < n) & separator_ok(t1)
        # a random lane change tries one direction only; a blocked lane's traffic tries both
        valid2 = wants & blocked & (t2 >= 0) & (t2 < n) & separator_ok(t2)
        safe1 = self._car_target_safe(t1, valid1)
        safe2 = self._car_target_safe(t2, valid2) & ~safe1
        start = safe1 | safe2
        target = torch.where(safe1, t1, t2)
        start = start & ~self._simultaneous_conflict(start, target)
        self.c_lc_from = torch.where(start, self.c_y, self.c_lc_from)
        self.c_lc_to = torch.where(start, self._lane_y(n, target), self.c_lc_to)
        self.c_lane = torch.where(start, target, self.c_lane)
        self.c_lc_active = self.c_lc_active | start
        self.c_lc_t = torch.where(start, torch.zeros_like(self.c_lc_t), self.c_lc_t)
        self.acc["car_lc"] += start.sum(1).to(torch.float32)
        self.acc["car_lc_try"] += (tries & ~blocked).sum(1).to(torch.float32)
        self.acc["car_lc_random"] += (start & ~blocked).sum(1).to(torch.float32)
        self.acc["car_lc_forced"] += (start & blocked).sum(1).to(torch.float32)

    # ------------------------------------------------------------------ step
    def step(self, a):
        cfg, rc, jc, veh, cc = self.cfg, self.cfg.reward, self.cfg.judge, self.cfg.veh, self.cfg.car
        dev, dt = self.device, cfg.dt
        a = torch.as_tensor(a, dtype=torch.long, device=dev)
        n_acc = len(cfg.action.acc_levels)
        lane_cmd = a // n_acc
        acc = torch.as_tensor(cfg.action.acc_levels, dtype=torch.float32, device=dev)[a % n_acc]
        live = self.alive.clone()
        t_now = self.t.to(torch.float32) * dt
        right = self.n_lanes - 1

        # ---- ego lane change start (committed for lc_duration seconds)
        start_r = live & (lane_cmd == 1) & (self.lane < right) & ~self.lc_active
        start_l = live & (lane_cmd == 2) & (self.lane > 0) & ~self.lc_active
        start = start_r | start_l
        new_lane = self.lane + start_r.to(torch.long) - start_l.to(torch.long)
        self.lc_from = torch.where(start, self.y, self.lc_from)
        self.lc_to = torch.where(start, self._lane_y(self.n_lanes, new_lane), self.lc_to)
        self.lane = new_lane
        self.lc_active = self.lc_active | start
        self.lc_t = torch.where(start, torch.zeros_like(self.lc_t), self.lc_t)
        self.lc_min_gap = torch.where(start, torch.full_like(self.lc_min_gap, INF), self.lc_min_gap)
        self.lc_max_need = torch.where(start, torch.zeros_like(self.lc_max_need), self.lc_max_need)
        self.lc_flagged = self.lc_flagged & ~start
        self.acc["n_lc"] += start.to(torch.float32)
        risky_before = self.flag["danger"] | self.flag["violation"]

        # ---- ego longitudinal
        v2 = (self.v + acc * dt).clamp(cfg.action.v_min, cfg.road.v_limit)
        dx = 0.5 * (self.v + v2) * dt
        self.v = torch.where(live, v2, self.v)
        self.x = torch.where(live, self.x + dx, self.x)
        self.acc["hard_brake"] += (live & (acc <= jc.hard_brake) & (self.v > 0.05)).to(torch.float32) * dt
        self.acc["v_min_ego"] = torch.where(live, torch.minimum(self.acc["v_min_ego"], self.v), self.acc["v_min_ego"])

        # ---- ego lateral
        lc_t2 = self.lc_t + dt
        frac = _smoothstep(lc_t2 / cfg.action.lc_duration)
        y_lc = self.lc_from + (self.lc_to - self.lc_from) * frac
        y_new = torch.where(self.lc_active, y_lc, self.y)
        dy = y_new - self.y
        yaw_new = torch.atan2(dy, dx.clamp(min=1e-3))
        done_lc = self.lc_active & (lc_t2 >= cfg.action.lc_duration - 0.5 * dt)
        y_new = torch.where(done_lc, self.lc_to, y_new)
        yaw_new = torch.where(done_lc | ~self.lc_active, torch.zeros_like(yaw_new), yaw_new)
        self.y = torch.where(live, y_new, self.y)
        self.yaw = torch.where(live, yaw_new, self.yaw)
        self.lc_t = torch.where(live & self.lc_active, lc_t2, self.lc_t)
        # zone violation (design doc, Metrics): the ego's centre crosses the lane line (half way through
        # the change, lc_duration / 2 after the start) at or after x_cctv; the episode continues
        half = 0.5 * cfg.action.lc_duration
        crossing = live & self.lc_active & (self.lc_t - dt < half - 1e-6) & (self.lc_t >= half - 1e-6)
        violation_now = crossing & (self.x >= self.x_cctv)
        self.flag["violation"] |= violation_now
        self.t = torch.where(live, self.t + 1, self.t)
        t_now = self.t.to(torch.float32) * dt
        fin = live & done_lc
        self.lc_end_t = torch.where(fin, t_now, self.lc_end_t)
        self.lc_active = self.lc_active & ~fin
        since_lc = t_now - self.lc_end_t
        lc_window = self.lc_active | (since_lc < jc.lc_window)

        # ---- occupancy after the ego moved; the reaction clock of every lane the ego occupies
        self._occupancy()
        self.in_lane_t = torch.where(self.ego_occ, self.in_lane_t + dt * live[:, None].to(torch.float32),
                                     torch.zeros_like(self.in_lane_t))

        # ---- other vehicles: lane-change decisions, then motion
        self._car_lane_changes(live)
        self._occupancy()
        reacted = (self.ego_occ & (self.in_lane_t >= cc.react_time - 1e-6)).float()
        # a follower reacts to a vehicle ahead that occupies its lane or has committed to moving into
        # it (turn signal and drift are visible at once), so a merging car that brakes is followed
        rel_cc = torch.einsum("nil,njl->nij", self.c_care.float(), self.c_care.float()) > 0
        rel_cc &= ~torch.eye(self.K, dtype=torch.bool, device=dev)[None] & self.c_pres[:, None, :]
        dxx = self.c_x[:, None, :] - self.c_x[:, :, None]
        g_cc = dxx - 0.5 * (self.c_len[:, :, None] + self.c_len[:, None, :])
        inf = torch.full_like(g_cc, INF)
        lead_gap, lead_i = torch.where(rel_cc & (dxx > 0), g_cc, inf).min(2)
        lead_v = torch.gather(self.c_v[:, None, :].expand(-1, self.K, -1), 2, lead_i[:, :, None])[:, :, 0]
        own_gap, own_v = lead_gap, lead_v                      # the leader in its own lane, ego excluded
        rel_e = torch.einsum("nil,nl->ni", self.c_care.float(), reacted) > 0
        g_e = self.x[:, None] - self.c_x - 0.5 * (self.c_len + veh.ego_l)
        e_lead = rel_e & (self.x[:, None] > self.c_x) & (g_e < lead_gap)
        lead_v = torch.where(e_lead, self.v[:, None].expand_as(lead_v), lead_v)
        lead_gap = torch.where(e_lead, g_e, lead_gap)
        has_lead = torch.isfinite(lead_gap)
        c_a = _idm(self.c_v, self.c_vdes, lead_gap, lead_v, has_lead, cc)
        # driver types (congestion): the ego "asks" for a driver's lane while it waits alongside in
        # the lane to the left of that driver
        dxe = self.x[:, None] - self.c_x
        asks = (self.c_pres & (self.c_lane == (self.lane + 1)[:, None]) & ~self.lc_active[:, None]
                & (dxe >= -cc.req_behind) & (dxe <= cc.req_ahead))
        ego_in_lane = torch.einsum("nil,nl->ni", self.c_care.float(), self.ego_occ.float()) > 0
        yielding = (self.c_dtype == DTYPE_YIELD) & (asks | ego_in_lane) & (self.x[:, None] > self.c_x - 0.5 * self.c_len)
        a_yield = _idm(self.c_v, self.c_vdes, g_e, self.v[:, None].expand_as(g_e), torch.ones_like(yielding), cc)
        a_yield = a_yield.clamp(min=cc.yield_decel)
        c_a = torch.where(yielding, torch.minimum(c_a, a_yield), c_a)
        competing = (self.c_dtype == DTYPE_COMPETE) & asks
        a_comp = _idm(self.c_v, self.c_vdes, own_gap, own_v, torch.isfinite(own_gap), cc,
                      s0=cc.compete_s0, T=cc.compete_T, a_max=cc.compete_a_max)
        c_a = torch.where(competing, a_comp, c_a)
        moving = self.c_pres & (self.c_kind != KIND_STOPPED)
        c_a = torch.where(moving, c_a, torch.zeros_like(c_a))
        c_v2 = (self.c_v + c_a * dt).clamp(min=0.0)
        lk = live[:, None]
        self.c_x = torch.where(lk, self.c_x + 0.5 * (self.c_v + c_v2) * dt, self.c_x)
        self.c_v = torch.where(lk, c_v2, self.c_v)
        self.c_a = torch.where(lk, c_a, self.c_a)
        c_lc_t2 = self.c_lc_t + dt
        c_frac = _smoothstep(c_lc_t2 / cc.lc_duration)
        c_y_lc = self.c_lc_from + (self.c_lc_to - self.c_lc_from) * c_frac
        c_y_new = torch.where(self.c_lc_active, c_y_lc, self.c_y)
        c_dy = c_y_new - self.c_y
        c_dx = (0.5 * (self.c_v + c_v2) * dt).clamp(min=1e-3)
        c_done = self.c_lc_active & (c_lc_t2 >= cc.lc_duration - 0.5 * dt)
        c_y_new = torch.where(c_done, self.c_lc_to, c_y_new)
        c_yaw = torch.where(self.c_lc_active & ~c_done, torch.atan2(c_dy, c_dx), torch.zeros_like(c_dy))
        self.c_y = torch.where(lk, c_y_new, self.c_y)
        self.c_yaw = torch.where(lk, c_yaw, self.c_yaw)
        self.c_lc_t = torch.where(lk & self.c_lc_active, c_lc_t2, self.c_lc_t)
        self.c_lc_active = self.c_lc_active & ~(lk & c_done)
        self._occupancy()

        # ---- judges: contact
        hit_car = self.c_pres & obb_overlap(
            self.x[:, None], self.y[:, None], self.yaw[:, None], veh.ego_l, veh.ego_w,
            self.c_x, self.c_y, self.c_yaw, self.c_len, self.c_wid)
        hit = live & hit_car.any(1)
        recent_lc = self.lc_active | (since_lc < jc.fault_window)
        fault = live & (hit_car & (recent_lc[:, None] | ~(self.c_x < self.x[:, None]))).any(1)

        # ---- judges: dangerous lane change (target-lane vehicles, RSS-style required deceleration)
        Lc = self.lane[:, None, None].expand(-1, self.K, 1)
        in_target = torch.gather(self.c_care, 2, Lc)[:, :, 0] & self.c_pres
        gap_c = (self.c_x - self.x[:, None]).abs() - 0.5 * (veh.ego_l + self.c_len)
        gap_c = torch.where(in_target, gap_c, torch.full_like(gap_c, INF))
        behind = in_target & (self.c_x < self.x[:, None])
        need_c = torch.where(behind, need_decel(gap_c, self.c_v - self.v[:, None], jc.decel_margin, jc.react_time),
                             torch.zeros_like(gap_c)).max(1).values
        gap_target = gap_c.min(1).values
        self.lc_min_gap = torch.where(lc_window, torch.minimum(self.lc_min_gap, gap_target), self.lc_min_gap)
        self.lc_max_need = torch.where(lc_window, torch.maximum(self.lc_max_need, need_c), self.lc_max_need)
        danger_now = (live & lc_window & ((gap_target < jc.danger_gap) | (need_c > jc.danger_decel))
                      & ~self.lc_flagged)
        self.lc_flagged |= danger_now
        self.flag["danger"] |= danger_now

        # ---- judges: the exit point, from which the rightmost lane is separated from the others
        in_right = (self.lane == right) & ~self.lc_active
        settled = in_right & (since_lc >= jc.lc_window - 1e-6)
        front, rear = self.x + 0.5 * veh.ego_l, self.x - 0.5 * veh.ego_l
        reached_now = live & settled & (rear >= self.x_exit) & ~hit
        missed_now = live & (front > self.x_exit) & ~in_right & ~hit
        self.acc["t_exit"] = torch.where(reached_now, t_now, self.acc["t_exit"])
        self.flag["reached"] |= reached_now
        self.flag["missed"] |= missed_now

        # ---- reward
        t_ref_now = self.x_exit / self.v_ref
        te_now = (1.0 - (t_now - t_ref_now) / jc.time_allow).clamp(0.0, 1.0)
        r = (rc.progress * dx / self.x_exit
             + (rc.exit_bonus + rc.exit_time_bonus * te_now) * reached_now.to(torch.float32)
             + rc.missed * missed_now.to(torch.float32)
             + rc.at_fault * fault.to(torch.float32)
             + rc.collision * (hit & ~fault).to(torch.float32)
             # the risk penalty is paid once per episode, at the first dangerous change or violation,
             # as the score applies the risk factor once: this keeps "contact is the most negative"
             + torch.where(danger_now, torch.full_like(dx, rc.danger), torch.full_like(dx, rc.violation))
             * ((danger_now | violation_now) & ~risky_before).to(torch.float32)
             + rc.lane_change * start.to(torch.float32))
        r = torch.where(live, r, torch.zeros_like(r))
        self.acc["return"] += r
        self.flag["collision"] |= hit
        self.flag["at_fault"] |= fault

        # ---- termination
        term = hit if rc.terminate_on_collision else torch.zeros_like(hit)
        timeout = live & (self.t >= cfg.steps)
        self.flag["timeout"] |= timeout & ~reached_now & ~missed_now
        done = (term | reached_now | missed_now | timeout) & live

        info = {}
        if bool(done.any()):
            idx = done.nonzero(as_tuple=True)[0]
            info["episode"] = self._episode(idx)
            self.ep_count += int(idx.numel())
            self.alive = self.alive & ~done
            if self.auto_reset:
                self._place(idx, self._sample(int(idx.numel())))
        return self.observe(), r, done, info

    def _episode(self, idx):
        jc = self.cfg.judge
        at_fault, collision, danger, violation = (self.flag[k][idx] for k in ("at_fault", "collision", "danger", "violation"))
        reached, missed, timeout = (self.flag[k][idx] for k in ("reached", "missed", "timeout"))
        t_exit = self.acc["t_exit"][idx]
        t_ref = self.x_exit[idx] / self.v_ref[idx]
        time_eff = torch.where(reached, (1.0 - (t_exit - t_ref) / jc.time_allow).clamp(0.0, 1.0),
                               torch.zeros_like(t_ref))
        success = (~collision) & (~danger) & (~violation) & reached
        # score = safety x exit x time efficiency: any contact -> 0; a dangerous lane change or a zone
        # violation -> risk_factor; exit missed or time over -> missed_factor instead of 0
        one = torch.ones_like(t_ref)
        s_safe = torch.where(collision, torch.zeros_like(one), torch.where(danger | violation, jc.risk_factor * one, one))
        s_exit = torch.where(reached, one, jc.missed_factor * one)
        s_time = torch.where(reached, jc.time_floor + (1.0 - jc.time_floor) * time_eff, one)
        score = s_safe * s_exit * s_time
        progress = (self.x[idx] / self.x_exit[idx]).clamp(0.0, 1.0)
        f32 = lambda z: z.to(torch.float32)
        return {
            "env_index": idx, "scenario": self.sc[idx].clone(),
            "success": f32(success), "at_fault": f32(at_fault), "collision": f32(collision),
            "danger": f32(danger), "violation": f32(violation), "reached": f32(reached), "missed": f32(missed & ~collision),
            "timeout": f32(timeout & ~collision),
            "score": score, "time_eff": time_eff, "t_exit": t_exit, "t_ref": t_ref,
            "progress": progress, "n_lc": self.acc["n_lc"][idx], "hard_brake": self.acc["hard_brake"][idx],
            "v_min_ego": self.acc["v_min_ego"][idx], "car_lc": self.acc["car_lc"][idx],
            "return": self.acc["return"][idx],
            "length": f32(self.t[idx]),
            "interventions": self.acc["interventions"][idx],
        }
